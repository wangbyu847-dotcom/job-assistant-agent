import json
import os
import shutil
import tempfile

from gates import check_gates, load_profile_with_meta

BASE_PROFILE = {
    "years_of_experience": 0,
    "english_level": "没过四级",
    "english_fluent": False,
}


def test_basic_hard_gates():
    jd = """1. 3年以上Python开发经验
2. 有5年以上经验者优先
3. 英语CET-6及以上
4. 能阅读英文技术文档"""
    failed = check_gates(jd, profile=BASE_PROFILE)
    assert len(failed) == 2, f"期望拦下2条，实际 {failed}"
    assert failed[0]["name"] == "年限" and "3年以上" in failed[0]["quote"]
    assert failed[0]["comparison"] == "你的档案：0 年经验；岗位要求：3年以上", failed[0]
    assert failed[1]["name"] == "英语" and "CET-6" in failed[1]["quote"]
    assert failed[1]["comparison"] == "你的档案：没过四级；岗位要求：六级（CET-6）及以上", failed[1]


def test_bug1_two_digit_years_and_no_year_number_false_positive():
    # Bug 1: 10年以上 以前匹配不到；同时不能误拦 2026年及以上 这种年份
    failed_10 = check_gates("1. 具备10年以上后端架构经验", profile=BASE_PROFILE)
    assert len(failed_10) == 1 and failed_10[0]["name"] == "年限", failed_10

    failed_15 = check_gates("1. 15年及以上研发管理经验", profile=BASE_PROFILE)
    assert len(failed_15) == 1 and failed_15[0]["name"] == "年限", failed_15

    failed_2026 = check_gates("1. 面向2026年及以上应届本科毕业生", profile=BASE_PROFILE)
    assert failed_2026 == [], f"不应误拦年份：{failed_2026}"


def test_bug2_case_insensitive_cet():
    # Bug 2: 小写 cet-4 / cet6 以前匹配不到
    failed_lower = check_gates("1. 英语通过cet-4及以上", profile=BASE_PROFILE)
    assert len(failed_lower) == 1 and failed_lower[0]["name"] == "英语", failed_lower

    failed_mixed = check_gates("1. 具备Cet6证书", profile=BASE_PROFILE)
    assert len(failed_mixed) == 1 and failed_mixed[0]["name"] == "英语", failed_mixed


def test_bug3_same_line_mixed_soft_word():
    # Bug 3: 同行混写“优先/加分”以前会整行放行
    failed_mixed = check_gates("1. 3年以上Python开发经验，有大厂背景优先", profile=BASE_PROFILE)
    assert len(failed_mixed) == 1 and failed_mixed[0]["name"] == "年限", failed_mixed

    failed_eng = check_gates("1. 英语四级及以上，口语流利加分", profile=BASE_PROFILE)
    assert len(failed_eng) == 1 and failed_eng[0]["name"] == "英语", failed_eng

    # 同分句带“优先/加分”或同行带“可放宽”应照常放行
    assert check_gates("1. 有3年以上工作经验者优先", profile=BASE_PROFILE) == []
    assert check_gates("1. 英语六级优先", profile=BASE_PROFILE) == []
    assert check_gates("1. 3年以上开发经验，优秀应届生可放宽", profile=BASE_PROFILE) == []


def test_bug4_exempt_clauses():
    # Bug 4: 明确豁免（不要求/无需四级）不应误拦
    assert check_gates("1. 本岗位不要求英语四级", profile=BASE_PROFILE) == []
    assert check_gates("1. 无需CET-4，能借助翻译工具阅读文档即可", profile=BASE_PROFILE) == []


def test_missing_profile_falls_back_to_default_with_same_results():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_missing_prof_")
    missing_path = os.path.join(tmp_dir, "profile_does_not_exist.json")
    try:
        prof, used_default = load_profile_with_meta(missing_path)
        assert used_default is True
        assert prof == BASE_PROFILE

        jd = "1. 3年以上Python开发经验\n2. 英语CET-4及以上\n3. 英语流利可作工作语言"
        assert check_gates(jd, profile_path=missing_path) == check_gates(jd, profile=BASE_PROFILE)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_temp_profiles_years_english_and_e1_fluency():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_prof_")
    try:
        # 1. 3 年经验临时档案：遇“3年以上”“三年以上”放行，遇“5年以上”拦下
        p_3y = os.path.join(tmp_dir, "profile_3y.json")
        with open(p_3y, "w", encoding="utf-8") as f:
            json.dump({"years_of_experience": 3, "english_level": "没过四级", "english_fluent": False}, f, ensure_ascii=False)

        assert check_gates("1. 3年以上Python开发经验", profile_path=p_3y) == []
        assert check_gates("1. 具备三年以上后端研发经验", profile_path=p_3y) == []
        f_5y = check_gates("1. 5年以上架构开发经验", profile_path=p_3y)
        assert len(f_5y) == 1 and f_5y[0]["name"] == "年限", f_5y
        assert f_5y[0]["comparison"] == "你的档案：3 年经验；岗位要求：5年以上", f_5y

        # 2. 过了四级临时档案：遇“CET-4及以上”“四级”放行，遇“CET-6”“六级”拦下
        p_cet4 = os.path.join(tmp_dir, "profile_cet4.json")
        with open(p_cet4, "w", encoding="utf-8") as f:
            json.dump({"years_of_experience": 0, "english_level": "四级", "english_fluent": False}, f, ensure_ascii=False)

        assert check_gates("1. 英语CET-4及以上", profile_path=p_cet4) == []
        assert check_gates("1. 通过英语四级考试", profile_path=p_cet4) == []
        f_cet6 = check_gates("1. 要求英语CET-6", profile_path=p_cet4)
        assert len(f_cet6) == 1 and f_cet6[0]["name"] == "英语", f_cet6
        assert f_cet6[0]["comparison"] == "你的档案：四级；岗位要求：六级（CET-6）及以上", f_cet6

        # 3. 过了六级临时档案：CET-4 与 CET-6 均放行；但若 english_fluent=false，仍拦“英语流利可作工作语言”
        p_cet6_no_fluent = os.path.join(tmp_dir, "profile_cet6_nf.json")
        with open(p_cet6_no_fluent, "w", encoding="utf-8") as f:
            json.dump({"years_of_experience": 0, "english_level": "六级", "english_fluent": False}, f, ensure_ascii=False)

        assert check_gates("1. 英语CET-4及以上\n2. 英语CET-6及以上", profile_path=p_cet6_no_fluent) == []
        f_fluent = check_gates("1. 英语流利可作工作语言", profile_path=p_cet6_no_fluent)
        assert len(f_fluent) == 1 and f_fluent[0]["name"] == "英语", f_fluent
        assert f_fluent[0]["comparison"] == "你的档案：英语不可作工作语言；岗位要求：英语流利 / 可作工作语言", f_fluent

        # 4. E1：english_fluent=true 时，“英语流利可作工作语言”放行；但未达证书门槛仍拦证书
        p_fluent = os.path.join(tmp_dir, "profile_fluent.json")
        with open(p_fluent, "w", encoding="utf-8") as f:
            json.dump({"years_of_experience": 0, "english_level": "四级", "english_fluent": True}, f, ensure_ascii=False)

        assert check_gates("1. 英语流利可作工作语言", profile_path=p_fluent) == []
        assert check_gates("1. 英语四级及以上，可作为工作语言", profile_path=p_fluent) == []
        assert len(check_gates("1. 要求CET-6，且英语流利可作工作语言", profile_path=p_fluent)) == 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_mandarin_working_language_not_blocked_as_english():
    assert check_gates("1. 团队日常工作语言为普通话", profile=BASE_PROFILE) == []
    assert check_gates("1. 工作语言为中文，无需海外出差", profile=BASE_PROFILE) == []
    # 明确涉及英语/英文的工作语言仍须拦截（english_fluent=False 时）
    assert len(check_gates("1. 英文作为工作语言", profile=BASE_PROFILE)) == 1
    assert len(check_gates("1. 英语流利可作工作语言", profile=BASE_PROFILE)) == 1
    assert len(check_gates("1. 英语四级及以上，可作为工作语言", profile={"years_of_experience": 0, "english_level": "四级", "english_fluent": False})) == 1


def test_range_years_and_skip_company_intro_years():
    prof_3y = {"years_of_experience": 3, "english_level": "四级", "english_fluent": False}

    # 1. 区间年限（3-5年 / 1~3年）按下限比对
    f_3_5_zero = check_gates("1. 3-5年Python开发经验", profile=BASE_PROFILE)
    assert len(f_3_5_zero) == 1 and f_3_5_zero[0]["required"] == "3年以上", f_3_5_zero
    assert check_gates("1. 3-5年Python开发经验", profile=prof_3y) == []
    assert check_gates("1. 1~3年工作经验", profile=prof_3y) == []
    f_5_8_3y = check_gates("1. 5-8年系统架构经验", profile=prof_3y)
    assert len(f_5_8_3y) == 1 and f_5_8_3y[0]["comparison"] == "你的档案：3 年经验；岗位要求：5年以上", f_5_8_3y

    # 2. 开头公司介绍写“成立10年以上”不应误判成个人工作年限门槛（全文含任职要求标题时跳过介绍段）
    jd_intro_years = """关于我们：
我们是成立10年以上的行业龙头科技公司，深耕企业级软件服务。
任职要求：
1. 熟练掌握 Python 开发。"""
    assert check_gates(jd_intro_years, profile=BASE_PROFILE) == []

    # 但任职要求里的 10年以上 依然必须拦截
    jd_req_years = """关于我们：
我们是成立10年以上的科技公司。
任职要求：
1. 10年以上架构经验。"""
    f_req = check_gates(jd_req_years, profile=BASE_PROFILE)
    assert len(f_req) == 1 and "10年以上架构经验" in f_req[0]["quote"], f_req


if __name__ == "__main__":
    test_basic_hard_gates()
    test_bug1_two_digit_years_and_no_year_number_false_positive()
    test_bug2_case_insensitive_cet()
    test_bug3_same_line_mixed_soft_word()
    test_bug4_exempt_clauses()
    test_missing_profile_falls_back_to_default_with_same_results()
    test_temp_profiles_years_english_and_e1_fluency()
    test_mandarin_working_language_not_blocked_as_english()
    test_range_years_and_skip_company_intro_years()
    print("check_gates.py 全部断言通过")
