from addcard import build_card

card, err = build_card("测试", "小项目", "做了个网页", ["Python", "Flask"], ["做过", "只用过一下"])
assert err is None and card == {
    "id": "测试",
    "title": "小项目",
    "skills": ["Python（做过）", "Flask（只用过一下）"],
    "text": "做了个网页",
}, f"合法填卡失败：{(card, err)}"

card2, err2 = build_card("测试", "小项目", "做了个网页", ["Python", "Flask"], ["做过", ""])
assert card2 is None and err2 == "技能「Flask」还没选熟练度", f"未选熟练度校验失败：{(card2, err2)}"

card3, err3 = build_card("测试", "小项目", "做了个网页", ["Python", ""], ["做过", ""])
assert err3 is None and card3["skills"] == ["Python（做过）"], f"空行跳过失败：{(card3, err3)}"

card4, err4 = build_card("测试", "", "做了个网页", ["Python"], ["做过"])
assert card4 is None and err4 == "编号、标题、经历描述都要填", f"空标题校验失败：{(card4, err4)}"

card5, err5 = build_card("测试", "小项目", "做了个网页", ["", ""], ["", ""])
assert card5 is None and err5 == "至少填一个技能", f"空技能校验失败：{(card5, err5)}"

print("check_addcard.py 全部断言通过")
