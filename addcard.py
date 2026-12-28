LEVELS = ["做过", "只用过一下"]

def build_card(card_id, title, text, names, levels):
    skills = []
    for name, level in zip(names, levels):
        name = name.strip()
        if not name:
            continue
        if level not in LEVELS:
            return None, f"技能「{name}」还没选熟练度"
        skills.append(f"{name}（{level}）")
    if not card_id.strip() or not title.strip() or not text.strip():
        return None, "编号、标题、经历描述都要填"
    if not skills:
        return None, "至少填一个技能"
    card = {"id": card_id.strip(), "title": title.strip(), "skills": skills, "text": text.strip()}
    return card, None