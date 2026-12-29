"""Shared lifecycle utility model with parameter-free operation routing."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MaskedAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        key_value = query if key_value is None else key_value
        attended, _ = self.attention(
            self.norm_q(query),
            self.norm_kv(key_value),
            self.norm_kv(key_value),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = query + self.dropout(attended)
        return query + self.dropout(self.feed_forward(self.norm_ff(query)))


class FieldComparison(nn.Module):
    """Match equal field roles, then combine evidence inside each item."""

    def __init__(self, semantic_dim: int, hidden: int):
        super().__init__()
        self.reduce = nn.Linear(semantic_dim, 32, bias=False)
        self.compare = nn.Sequential(nn.Linear(32 * 4 + 5, 48), nn.GELU())
        self.combine = nn.Sequential(nn.Linear(48 * 3, hidden), nn.GELU())
        self.norm = nn.LayerNorm(hidden)

    def forward(self, fields, field_mask, state, state_mask, alignment):
        # Last ten dimensions are time (6) and SOURCE/Cue/Tag/Content (4).
        roles = fields[..., -3:].masked_fill(field_mask.unsqueeze(-1), 0)
        candidate = roles.transpose(1, 2) @ fields[..., :-10]
        present = roles.sum(1) > 0
        memory_roles = state[..., -3:].bool() & present[:, None, None, :]
        memory_roles = memory_roles & ~state_mask.unsqueeze(-1)
        left = F.normalize(candidate, dim=-1)
        right = F.normalize(state[..., :-10], dim=-1)
        # One routed candidate per role. A Content operation has no Cue.
        batch, items, width = state.shape[:3]
        role = memory_roles.reshape(batch, -1, 3).to(left.dtype)
        selected = (role @ left).reshape_as(right)
        sim = (selected * right).sum(-1, keepdim=True)
        a = self.reduce(selected)
        b = self.reduce(right)
        if alignment is None:
            alignment = sim.new_zeros(batch, items, width, 4)
        match = self.compare(torch.cat(
            (a, b, (a - b).abs(), a * b, sim, alignment), -1
        ))
        pooled = []
        floor = torch.finfo(match.dtype).min
        for mask in memory_roles.unbind(-1):
            value = match.masked_fill(~mask.unsqueeze(-1), floor).amax(2)
            pooled.append(value.masked_fill(~mask.any(2, keepdim=True), 0))
        items = self.combine(torch.cat(pooled, -1))
        valid = memory_roles.any(-1).any(-1)
        out = items.masked_fill(~valid.unsqueeze(-1), floor).amax(1)
        return self.norm(out.masked_fill(~valid.any(1, keepdim=True), 0)).masked_fill(
            ~valid.any(1, keepdim=True), 0
        )


class LifecycleUtilityModel(nn.Module):
    """Shared lifecycle scorer. Set cue_relation_state_count=None for RETRIEVE.

    ``operation`` performs explicit, parameter-free dispatch.  Both routes use
    exactly the same projection, attention blocks, factor head, and signed
    utility head; there is deliberately no operation embedding or route-specific
    learned head.  The encoder routes different semantic fields into query and
    support sequences before this model is called.
    """

    def __init__(
        self,
        input_dim: int,
        factor_count: int = 7,
        hidden_dim: int = 384,
        num_heads: int = 6,
        dropout: float = 0.1,
        structural_dim: int = 0,
        relation_state_count: int = 9,
        cue_relation_state_count: int | None = 4,
        comparison: str = "none",
        utility_inputs: str = "latent_factors",
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.input_dim = input_dim
        self.factor_count = factor_count
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.structural_dim = structural_dim
        self.relation_state_count = relation_state_count
        self.cue_relation_state_count = cue_relation_state_count
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.empty_support = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.empty_state = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.query_block = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.support_block = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.state_item_block = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.state_blocks = nn.ModuleList([
            MaskedAttentionBlock(hidden_dim, num_heads, dropout),
            MaskedAttentionBlock(hidden_dim, num_heads, dropout),
        ])
        self.context_block = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.query_to_support = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.query_to_state = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.query_to_context = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        # Semantic Cue neighbors are runtime-visible evidence and must not be
        # disabled merely because no numeric structural features are present.
        self.neighbor_block = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        self.query_to_neighbor = MaskedAttentionBlock(hidden_dim, num_heads, dropout)
        if structural_dim:
            self.structural_projection = nn.Sequential(
                nn.Linear(structural_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
        self.shared_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.relation_shared_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.utility_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.factor_head = nn.Linear(hidden_dim, factor_count)
        self.utility_head = nn.Linear(hidden_dim + factor_count, 1)
        self.relation_head = nn.Linear(hidden_dim, relation_state_count)
        if comparison not in {"none", "field", "token"}:
            raise ValueError("unknown comparison mode")
        self.comparison = comparison
        if comparison != "none":
            self.field_comparison = FieldComparison(input_dim - 10, hidden_dim)
        self.utility_inputs = utility_inputs
        if utility_inputs not in ("latent_factors", "latent_factors_relations", "factors_relations"):
            raise ValueError("Unknown utility inputs")
        if utility_inputs != "latent_factors":
            if cue_relation_state_count is not None:
                raise ValueError("Explicit relation fusion requires a shared relation vocabulary")
            # Initialize the common backbone and auxiliary heads identically in all arms.
            # Keep the old utility weights for the shared columns of B.
            include_latent = utility_inputs == "latent_factors_relations"
            width = (hidden_dim if include_latent else 0) + factor_count + relation_state_count
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                head = nn.Linear(width, 1)
                if include_latent:
                    head.weight[:, :-relation_state_count].copy_(self.utility_head.weight)
                    head.bias.copy_(self.utility_head.bias)
            self.utility_head = head

    def _project(self, value: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            self.input_projection(value), (self.hidden_dim,)
        )

    @staticmethod
    def _select(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return value.index_select(0, indices)

    @staticmethod
    def _pool(value: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        valid = (~padding_mask).unsqueeze(-1).to(value.dtype)
        return (value * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _install_empty_token(
        value: torch.Tensor,
        padding_mask: torch.Tensor,
        empty_token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        empty_rows = padding_mask.all(dim=1)
        if not empty_rows.any():
            return value, padding_mask
        value = value.clone()
        padding_mask = padding_mask.clone()
        value[empty_rows, 0] = empty_token[0, 0]
        padding_mask[empty_rows, 0] = False
        return value, padding_mask

    def _forward_shared(
        self,
        query: torch.Tensor,
        query_mask: torch.Tensor,
        support: torch.Tensor,
        support_mask: torch.Tensor,
        state: torch.Tensor,
        state_field_mask: torch.Tensor,
        state_item_mask: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        neighbor: torch.Tensor,
        neighbor_mask: torch.Tensor,
        structural_features: torch.Tensor,
        alignment: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        comparison = None
        if self.comparison != "none":
            comparison = self.field_comparison(
                torch.cat((query, support), 1), torch.cat((query_mask, support_mask), 1),
                state, state_field_mask, alignment,
            )
        query = self._project(query)
        support = self._project(support)
        state = self._project(state)
        context = self._project(context)
        neighbor = self._project(neighbor)
        support, support_mask = self._install_empty_token(
            support, support_mask, self.empty_support
        )

        query = self.query_block(query, key_padding_mask=query_mask)
        support = self.support_block(support, key_padding_mask=support_mask)
        batch_size, item_count, field_count, hidden_dim = state.shape
        state_fields = state.reshape(
            batch_size * item_count, field_count, hidden_dim
        )
        flat_field_mask = state_field_mask.reshape(
            batch_size * item_count, field_count
        )
        state_fields, flat_field_mask = self._install_empty_token(
            state_fields, flat_field_mask, self.empty_state
        )
        state_fields = self.state_item_block(
            state_fields, key_padding_mask=flat_field_mask
        )
        item_state = self._pool(state_fields, flat_field_mask).reshape(
            batch_size, item_count, hidden_dim
        )
        item_state, state_item_mask = self._install_empty_token(
            item_state, state_item_mask, self.empty_state
        )
        for block in self.state_blocks:
            item_state = block(item_state, key_padding_mask=state_item_mask)
        # Each field remains directly visible to cross-attention while the
        # contextualized item vector carries its Cue--Tag--Content binding.
        state_fields = state_fields.reshape(
            batch_size, item_count, field_count, hidden_dim
        ) + item_state.unsqueeze(2)
        state = state_fields.reshape(
            batch_size, item_count * field_count, hidden_dim
        )
        state_mask = (
            state_field_mask | state_item_mask.unsqueeze(-1)
        ).reshape(batch_size, item_count * field_count)
        state, state_mask = self._install_empty_token(
            state, state_mask, self.empty_state
        )
        query = self.query_to_support(query, support, support_mask)
        query = self.query_to_state(query, state, state_mask)
        has_neighbors = ~neighbor_mask.all(dim=1)
        if has_neighbors.any():
            selected_neighbor = neighbor[has_neighbors]
            selected_mask = neighbor_mask[has_neighbors]
            selected_neighbor = self.neighbor_block(
                selected_neighbor, key_padding_mask=selected_mask
            )
            selected_query = self.query_to_neighbor(
                query[has_neighbors], selected_neighbor, selected_mask
            )
            query = query.clone()
            query[has_neighbors] = selected_query
        relation_pooled = self._pool(query, query_mask)
        if comparison is not None:
            relation_pooled = relation_pooled + comparison
        if self.structural_dim:
            relation_pooled = relation_pooled + self.structural_projection(
                structural_features
            )
        # Relation state is determined by the candidate and visible Top-K.
        # Keep SOURCE/context out of this auxiliary branch, then fuse the
        # learned relational representation back into the final utility path.
        relation_latent = self.relation_shared_head(relation_pooled)
        relation_logits = self.relation_head(relation_latent)

        context = self.context_block(context, key_padding_mask=context_mask)
        query = self.query_to_context(query, context, context_mask)
        semantic_pooled = self._pool(query, query_mask)
        if self.structural_dim:
            semantic_pooled = semantic_pooled + self.structural_projection(
                structural_features
            )
        semantic_latent = self.shared_head(semantic_pooled)
        latent = self.utility_fusion(torch.cat(
            (semantic_latent, relation_latent), dim=1
        ))
        factor_scores = torch.sigmoid(self.factor_head(latent))
        inputs = [factor_scores]
        if self.utility_inputs != "factors_relations":
            inputs.insert(0, latent)
        if self.utility_inputs != "latent_factors":
            # Predicted probabilities only. Utility gradients reach the relation head.
            inputs.append(relation_logits.softmax(dim=-1))
        utility_logit = self.utility_head(torch.cat(inputs, dim=1)).squeeze(-1)
        delta_utility = torch.tanh(utility_logit)
        return factor_scores, utility_logit, delta_utility, relation_logits

    def forward(
        self,
        query: torch.Tensor,
        query_mask: torch.Tensor,
        support: torch.Tensor,
        support_mask: torch.Tensor,
        state: torch.Tensor,
        state_field_mask: torch.Tensor,
        state_item_mask: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        neighbor: torch.Tensor,
        neighbor_mask: torch.Tensor,
        structural_features: torch.Tensor,
        operation: torch.Tensor,
        alignment: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if (self.comparison == "token") != (alignment is not None):
            raise ValueError("token alignment data and checkpoint comparison mode disagree")
        if operation.ndim != 1 or operation.shape[0] != query.shape[0]:
            raise ValueError("operation must contain one route id per batch row")
        unknown = set(operation.detach().cpu().tolist()) - {0, 1}
        if unknown:
            raise ValueError(f"unknown operation route ids: {sorted(unknown)}")
        route_indices = []
        route_factors = []
        route_logits = []
        route_deltas = []
        route_relations = []
        # Explicit dispatch makes operation part of the computation while both
        # routes call the exact same learned function.
        for route in (0, 1):
            indices = torch.nonzero(operation == route, as_tuple=False).squeeze(1)
            if not indices.numel():
                continue
            route_outputs = self._forward_shared(
                self._select(query, indices),
                self._select(query_mask, indices),
                self._select(support, indices),
                self._select(support_mask, indices),
                self._select(state, indices),
                self._select(state_field_mask, indices),
                self._select(state_item_mask, indices),
                self._select(context, indices),
                self._select(context_mask, indices),
                self._select(neighbor, indices),
                self._select(neighbor_mask, indices),
                self._select(structural_features, indices),
                self._select(alignment, indices) if alignment is not None else None,
            )
            route_indices.append(indices)
            route_factors.append(route_outputs[0])
            route_logits.append(route_outputs[1])
            route_deltas.append(route_outputs[2])
            relation_logits = route_outputs[3]
            # Parameter-free route mask: Cue and Content use disjoint state
            # vocabularies while sharing the same learned auxiliary head.
            if self.cue_relation_state_count is None:
                # EXPAND and SELECT have the same six semantic relations.
                pass
            elif route == 0:
                relation_logits[:, self.cue_relation_state_count:] = -1e4
            else:
                relation_logits[:, :self.cue_relation_state_count] = -1e4
            route_relations.append(relation_logits)
        # Concatenate route batches and restore the caller's original order.
        # This remains fully differentiable, unlike assigning into detached
        # preallocated output tensors.
        order = torch.cat(route_indices)
        inverse = torch.argsort(order)
        return {
            "factor_scores": torch.cat(route_factors).index_select(0, inverse),
            "utility_logit": torch.cat(route_logits).index_select(0, inverse),
            "delta_utility": torch.cat(route_deltas).index_select(0, inverse),
            "relation_logits": torch.cat(route_relations).index_select(0, inverse),
        }

    def checkpoint_config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "factor_count": self.factor_count,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "structural_dim": self.structural_dim,
            "relation_state_count": self.relation_state_count,
            "cue_relation_state_count": self.cue_relation_state_count,
            "comparison": self.comparison,
            "utility_inputs": self.utility_inputs,
        }
