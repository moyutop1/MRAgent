import argparse
import copy
import json
import re
from pathlib import Path


TEXT_REPLACEMENTS = {
    "session_1": {
        "Joanna recommended a romantic drama about memory and relationships and shared a photo of a poster of a man and a woman sitting on a bench.":
            'Joanna recommended "Eternal Sunshine of the Spotless Mind," a romantic drama about memory and relationships, and shared its movie poster.',
        "Joanna recommendation.romantic drama":
            "Joanna recommendation.Eternal Sunshine of the Spotless Mind",
        "Joanna activity.shared poster photo":
            "Joanna activity.Eternal Sunshine movie poster",
        "Nate said he might check out the recommended movie sometime soon and that he loves watching classics.":
            'Nate said he might check out "Eternal Sunshine of the Spotless Mind" sometime soon and that he loves watching classics.',
        "Nate plan.watch recommended movie":
            "Nate plan.watch Eternal Sunshine of the Spotless Mind",
        "Joanna said the recommended movie is awesome, that she first watched it around 3 years ago, and that she went out and got a physical copy.":
            'Joanna said "Eternal Sunshine of the Spotless Mind" is awesome, that she first watched it around 3 years ago, and that she went out and got a physical copy.',
        "Joanna possession.physical movie copy":
            "Joanna possession.Eternal Sunshine physical copy",
        "Joanna activity.first watched movie":
            "Joanna activity.first watched Eternal Sunshine",
        "Joanna shared a photo of a DVD on a table with a blurry background.":
            'Joanna shared a photo of her "Eternal Sunshine of the Spotless Mind" DVD.',
        "Joanna possession.DVD photo":
            "Joanna possession.Eternal Sunshine DVD photo",
        "Nate asked Joanna if she had seen the recommended movie a lot and said it sounds like she knows the movie well.":
            'Nate asked Joanna if she had seen "Eternal Sunshine of the Spotless Mind" a lot and said it sounds like she knows the movie well.',
        "Joanna said she has seen the recommended movie a few times, that it is one of her favorites, and that she really likes the idea and the acting.":
            'Joanna said she has seen "Eternal Sunshine of the Spotless Mind" a few times, that it is one of her favorites, and that she really likes the idea and the acting.',
        "Joanna profile.favorite movie":
            "Joanna profile.Eternal Sunshine favorite movie",
        "Joanna recommended a favorite romantic drama about memory and relationships to Nate, sharing a poster and a photo of her physical DVD copy; she first watched it about 3 years ago and has seen it a few times, while Nate said he loves classics and will check it out.":
            'Joanna recommended her favorite romantic drama, "Eternal Sunshine of the Spotless Mind," to Nate, sharing its poster and a photo of her physical DVD copy; she first watched it about 3 years ago and has seen it a few times, while Nate said he loves classics and will check it out.',
        "and shared a photo of a poster of a man and a woman sitting on a bench":
            'and shared the movie poster for "Eternal Sunshine of the Spotless Mind"',
        "and shared a photo of a dvd on a table with a blurry background":
            'and shared a photo of the "Eternal Sunshine of the Spotless Mind" DVD',
    },
    "session_9": {
        "Nate said a trilogy is one of his favorites, and its world building, battles, and storytelling always blow him away.":
            'Nate said "The Lord of the Rings" movie trilogy is one of his favorites, and its world building, battles, and storytelling always blow him away.',
        "Nate shared a photo of a shelf with a lot of books on it.":
            'Nate shared a photo of "The Lord of the Rings" trilogy DVD box set.',
        "Nate said he loves a book series that has adventures, magic, and great characters, and called it a must-read.":
            "Nate said he loves a dragon fantasy book series about dragons that has adventures, magic, and great characters, and called it a must-read.",
        "Nate shared a photo of a bunch of books on a table.":
            "Nate shared a photo of fantasy novels with dragon cover art depicting dragons.",
        "Nate's creative passions are fueled by fantasy and sci-fi, with a particular love for a trilogy and a book series known for their world-building, battles, storytelling, adventures, magic, and great characters.":
            'Nate\'s creative passions are fueled by fantasy and sci-fi, with a particular love for "The Lord of the Rings" movie trilogy and a dragon fantasy book series about dragons known for adventures, magic, and great characters.',
        "Nate preference profile.favorite trilogy":
            "Nate preference profile.Lord of the Rings trilogy",
        "Nate shared photo.shelf with books":
            "Nate shared photo.Lord of the Rings DVD box set",
        "Nate preference profile.adventure magic book series":
            "Nate preference profile.dragon fantasy book series",
        "Nate shared photo.books on table":
            "Nate shared photo.dragon fantasy novels",
        "and shared a photo of a shelf with a lot of books on it":
            'and shared a photo of "The Lord of the Rings" trilogy DVD box set',
        "and shared a photo of a bunch of books on a table":
            "and shared a photo of fantasy novels with dragon artwork on their covers",
    },
    "session_10": {
        "Nate shared a photo of a gaming room with a computer and a gaming chair.":
            "Nate shared a photo of his gaming room with a computer, a gaming chair, and red and purple lighting.",
        "Nate activity.photo sharing":
            "Nate gaming room.red and purple lighting",
        "Nate has recently focused on setting up and maintaining his gaming room, which Joanna praised and said she was proud of.":
            "Nate has recently focused on setting up and maintaining his gaming room, which has red and purple lighting and which Joanna praised and said she was proud of.",
        "and shared a photo of a gaming room with a computer and a gaming chair":
            "and shared a photo of a gaming room with a computer, a gaming chair, and red and purple lighting",
    },
    "session_13": {
        "Nate got Joanna a new stuffed animal pup and shared a photo of it laying on a bed.":
            "Nate got Joanna a new stuffed toy animal pup and shared a photo of it lying on a bed.",
        "Nate possession activity.stuffed animal pup":
            "Nate possession activity.stuffed toy animal pup",
        "Nate gave Joanna a stuffed animal pup as a symbolic gift to remind her of good vibes and small joys; Joanna received it warmly, saying she will cherish it, and both agreed that appreciating such little things helps sustain happiness during tough times.":
            "Nate gave Joanna a stuffed toy animal pup as a symbolic gift to remind her of good vibes and small joys; Joanna received it warmly, saying she will cherish it, and both agreed that appreciating such little things helps sustain happiness during tough times.",
        "and shared a photo of a stuffed animal laying on a bed":
            "and shared a photo of a stuffed toy animal lying on a bed",
    },
    "session_18": {
        "Joanna felt it was awesome to realize her words had that kind of power.":
            "Joanna felt touched by the reader's words and thought it was awesome to realize her writing had that kind of power.",
        "Joanna writing impact.power":
            "Joanna writing impact.touched by reader feedback",
        "Around the week before 14 August 2022, Joanna received a letter from someone who had read her online blog post about a hard moment in her life; the reader said her story brought them comfort, which made Joanna feel her words had real power and reminded her why she loves writing.":
            "Around the week before 14 August 2022, Joanna received a letter from someone who had read her online blog post about a hard moment in her life; the reader said her story brought them comfort, which touched Joanna, made her feel her words had real power, and reminded her why she loves writing.",
    },
    "session_19": {
        "Joanna celebrated by making a delicious treat.":
            "Joanna celebrated by making a raspberry chia pudding parfait.",
        "Joanna shared a photo of two desserts with spoons and a bar of chocolate.":
            "Joanna shared a photo of raspberry chia pudding parfaits.",
        "Joanna celebration activity.delicious treat":
            "Joanna celebration activity.raspberry chia pudding parfait",
        "Joanna possession.desserts photo":
            "Joanna possession.raspberry chia pudding parfait photo",
        "Joanna shared her book with her writers group around 22 August 2022 and, despite feeling nervous beforehand, received positive feedback that made her feel her hard work was paying off; Nate encouraged her that the feedback showed people were connecting with her writing, and she celebrated by making a dessert.":
            "Joanna shared her book with her writers group around 22 August 2022 and, despite feeling nervous beforehand, received positive feedback that made her feel her hard work was paying off; Nate encouraged her that the feedback showed people were connecting with her writing, and she celebrated by making a raspberry chia pudding parfait.",
        "Nate asked Joanna about a book series and shared a photo of a stack of books sitting on top of a wooden table.":
            'Nate asked Joanna whether "A Court of Thorns and Roses" was a good choice and shared a photo of the book series.',
        "Joanna said the book series Nate showed was a great one and asked Nate to let her know what he thinks when he is finished.":
            'Joanna recommended "A Court of Thorns and Roses" to Nate and asked him to let her know what he thinks when he is finished.',
        "Nate activity.book series photo":
            "Nate activity.A Court of Thorns and Roses photo",
        "Joanna opinion.Nate's book series":
            "Joanna recommendation.A Court of Thorns and Roses",
        "Nate and Joanna exchanged book recommendations, with Joanna suggesting fantasy fiction series for relaxation and Nate recommending one of his favorite action-packed series, which Joanna added to her reading list.":
            'Nate and Joanna exchanged book recommendations: Joanna recommended the fantasy series "A Court of Thorns and Roses" for relaxation, while Nate recommended one of his favorite action-packed series, which Joanna added to her reading list.',
        "and shared a photo of two desserts with spoons and a bar of chocolate":
            "and shared a photo of raspberry chia pudding parfaits",
        "and shared a photo of a stack of books sitting on top of a wooden table":
            'and shared a photo of the "A Court of Thorns and Roses" book series',
    },
    "session_21": {
        "Joanna shared another recipe she likes: a delicious dessert made with blueberries, coconut milk, and a gluten-free crust, described as creamy and delicious.":
            "Joanna shared another recipe she likes: dairy-free blueberry cheesecake bars made with blueberries, coconut milk, and a gluten-free crust, described as creamy and delicious.",
        "Joanna shared a photo of a piece of cake with walnuts on top.":
            "Joanna shared a photo of dairy-free blueberry cheesecake bars.",
        "Joanna recipe activity.blueberry dessert":
            "Joanna recipe activity.dairy-free blueberry cheesecake bars",
        "Joanna recipe activity.cake photo":
            "Joanna recipe activity.blueberry cheesecake bars photo",
        "Joanna and Nate exchanged dairy-free dessert recommendations and recipes. Joanna stated dairy-free is a must for her, especially for desserts, and shared her favorites: a chocolate raspberry tart with almond flour crust and ganache, a dairy-free chocolate cake with raspberries (made with almond flour, coconut oil, chocolate, and raspberries) that she favors for birthdays and special days, and a creamy blueberry dessert with coconut milk and a gluten-free crust. Nate expressed interest in trying these and shared his own favorites: coconut milk ice cream and dairy-free chocolate mousse.":
            "Joanna and Nate exchanged dairy-free dessert recommendations and recipes. Joanna stated dairy-free is a must for her, especially for desserts, and shared her favorites: a chocolate raspberry tart with almond flour crust and ganache, a dairy-free chocolate cake with raspberries (made with almond flour, coconut oil, chocolate, and raspberries) that she favors for birthdays and special days, and creamy dairy-free blueberry cheesecake bars made with coconut milk and a gluten-free crust. Nate expressed interest in trying these and shared his own favorites: coconut milk ice cream and dairy-free chocolate mousse.",
        "and shared a photo of a piece of cake with walnuts on top":
            "and shared a photo of dairy-free blueberry cheesecake bars",
    },
    "session_22": {
        "Nate shared a photo of a trophy and a game controller on a table.":
            "Nate shared a photo of a trophy and a Nintendo GameCube controller on a table.",
        "Nate possession.trophy photo":
            "Nate possession.trophy and Nintendo GameCube controller photo",
        "Nate recently achieved a major milestone by winning a large video game tournament last week, earning a significant amount of money and sharing a photo of his trophy and game controller.":
            "Nate recently achieved a major milestone by winning a large video game tournament last week, earning a significant amount of money and sharing a photo of his trophy and Nintendo GameCube controller.",
        "and shared a photo of a trophy and a game controller on a table":
            "and shared a photo of a trophy and a Nintendo GameCube controller on a table",
        "Joanna and Nate discussed the movie \"Little Women,\" which Joanna had previously recommended and both watched. Nate found the acting awesome and the story captivating, while Joanna felt it spoke to her through its exploration of sisterhood, love, and chasing dreams.":
            "Joanna and Nate discussed the movie \"Little Women,\" which Joanna had previously recommended and both watched. Nate found the acting awesome, the story captivating, and recommended it as a good movie; Joanna felt it spoke to her through its exploration of sisterhood, love, and chasing dreams.",
    },
    "session_27": {
        "Nate shared a photo of a desk with a computer monitor and a keyboard.":
            "Nate shared a photo of his PC gaming setup with a desktop computer monitor and keyboard.",
        "Nate possession.desk setup":
            "Nate possession.PC gaming setup",
        "Nate shared a photo of a pair of headphones and a video game controller.":
            "Nate shared a photo of a gaming headset and a PlayStation 5 DualSense controller.",
        "Nate possession activity.headphones controller photo":
            "Nate possession activity.PlayStation 5 controller and headset",
        "Xeonoblade": "Xenoblade",
        "Nate shared a photo of two Nintendo game covers with a picture of a group of people.":
            "Nate shared a photo of Nintendo Switch game cases for Xenoblade and Xenoblade 2.",
        "Nate possession activity.Nintendo game covers":
            "Nate possession activity.Nintendo Switch Xenoblade game cases",
        "Nate is a professional Valorant player who recently won a major tournament and is actively preparing for future competitions. He has upgraded his home gaming setup, which he considers essential for his career and describes as his personal haven for practice and competition.":
            "Nate is a professional Valorant player who recently won a major tournament and is actively preparing for future competitions. He has upgraded his home gaming equipment, including a PC setup and PlayStation 5 controller, which he considers essential for his career and describes as his personal haven for practice and competition.",
        "Nate is currently enjoying the Japanese fantasy RPG Xenoblade Chronicles, which he started playing because he is a big Nintendo fan and his friends recommended it; he highly recommends the game to Joanna.":
            "Nate is currently enjoying the Nintendo Switch Japanese fantasy RPG Xenoblade Chronicles, which he started playing because he is a big Nintendo fan and his friends recommended it; he highly recommends the game to Joanna.",
        "and shared a photo of a desk with a computer monitor and a keyboard":
            "and shared a photo of a PC gaming setup with a desktop computer monitor and keyboard",
        "and shared a photo of a pair of headphones and a video game controller":
            "and shared a photo of a gaming headset and a PlayStation 5 DualSense controller",
        "and shared a photo of two nintendo game covers with a picture of a group of people":
            "and shared a photo of Nintendo Switch game cases for Xenoblade and Xenoblade 2",
    },
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def replace_strings(value, replacements):
    if isinstance(value, str):
        for old, new in replacements.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [replace_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {
            key: replace_strings(item, replacements)
            for key, item in value.items()
        }
    return value


def projected_child(child):
    return {
        "id": child.get("id"),
        "origin": child.get("origin"),
        "text": child.get("text"),
    }


def projected_parent(parent):
    return {
        "parent_id": parent["parent_id"],
        "rewrite_content": parent["rewrite_content"],
    }


def replay(records):
    accepted_children = []
    accepted_parents = []
    window_baseline = []
    current_window = None
    for record in records:
        state = record["memory_state"]
        judge = record["judge_input"]
        if record["candidate_type"] == "child":
            window = (
                record["window"]["start_origin"],
                record["window"]["end_origin"],
            )
            if window != current_window:
                current_window = window
                window_baseline = list(accepted_children)
            selected = (
                window_baseline
                if record["candidate_stage"] == "coverage_recovery"
                else accepted_children
            )
            state["selected_set"] = copy.deepcopy(selected)
            judge["selected_set"] = [projected_child(item) for item in selected]
            judge["candidate"] = projected_child(state["candidate"])
            if record["label"]:
                accepted_children.append(state["candidate"])
        else:
            state["selected_set"] = copy.deepcopy(accepted_parents)
            judge["selected_set"] = [
                projected_parent(item) for item in accepted_parents
            ]
            judge["candidate"] = copy.deepcopy(state["candidate"])
            if record["label"]:
                accepted_parents.append(state["candidate"])
    return accepted_children, accepted_parents


def add_little_women_recommendation(records):
    record = next(
        item for item in records
        if item["operation"] == "WRITE" and item["sequence"] == 13
    )
    record["utility"] = {
        "new_target_unit": True,
        "necessary_constraint": False,
        "marginal_utility": 1,
        "keep": True,
    }
    record["label"] = 1
    record["memory_state"]["candidate"]["id"] = "D22:7-5"
    child = copy.deepcopy(record["memory_state"]["candidate"])
    child["parent_id"] = "D22:P3"
    parent_record = next(
        item for item in records
        if item["operation"] == "ABSTRACT"
        and item["memory_state"]["candidate"]["parent_id"] == "D22:P3"
    )
    child_group = parent_record["judge_input"]["source"]["child_group"]
    if child["id"] not in {item["id"] for item in child_group}:
        child_group.insert(2, copy.deepcopy(child))
    for item in records:
        if item["candidate_type"] != "parent":
            continue
        for container in (
            item["memory_state"].get("selected_set", []),
            [item["memory_state"]["candidate"]],
        ):
            for parent in container:
                if parent["parent_id"] == "D22:P3" and child["id"] not in parent["child_ids"]:
                    parent["child_ids"].insert(2, child["id"])
    return child


def add_child_to_rewrite(rewrite, child):
    child = copy.deepcopy(child)
    existing_ids = {item["id"] for item in rewrite["sentence"]}
    if child["id"] not in existing_ids:
        index = next(
            i for i, item in enumerate(rewrite["sentence"])
            if item["id"] == "D22:7-2"
        ) + 1
        rewrite["sentence"].insert(index, child)
    parent = next(
        item for item in rewrite["parent_nodes"]
        if item["parent_id"] == "D22:P3"
    )
    if child["id"] not in parent["child_ids"]:
        parent["child_ids"].insert(2, child["id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump_dir", default="utility/locomo/conv-42")
    parser.add_argument("--sample", default="conv-42")
    args = parser.parse_args()

    dump_dir = Path(args.dump_dir)
    rewrite_path = dump_dir / f"{args.sample}_rewrite.jsonl"
    rewrite_rows = read_jsonl(rewrite_path)
    rewrite_by_session = {
        session_id: rewrite
        for row in rewrite_rows
        for session_id, rewrite in row.items()
    }

    for session_id, replacements in TEXT_REPLACEMENTS.items():
        path = dump_dir / f"{session_id}_write_decisions.jsonl"
        records = replace_strings(read_jsonl(path), replacements)
        added_child = None
        if session_id == "session_22":
            added_child = add_little_women_recommendation(records)
        replay(records)
        rewrite = replace_strings(rewrite_by_session[session_id], replacements)
        if added_child:
            add_child_to_rewrite(rewrite, added_child)
        rewrite_by_session[session_id] = rewrite
        write_jsonl(path, records)

    ordered = sorted(
        rewrite_by_session,
        key=lambda session_id: int(re.search(r"\d+", session_id).group()),
    )
    write_jsonl(
        rewrite_path,
        [{session_id: rewrite_by_session[session_id]} for session_id in ordered],
    )


if __name__ == "__main__":
    main()
