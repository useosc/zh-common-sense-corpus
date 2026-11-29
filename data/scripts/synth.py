"""Generate the synthetic common-sense corpus (buckets T0/T1/T2/T3).

Output: data/processed/synth.jsonl.gz with {"text", "bucket", "source"}.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random

from facts import FACTS

PROVINCES = [
    ("北京市", "北京", "华北"), ("天津市", "天津", "华北"), ("河北省", "石家庄", "华北"),
    ("山西省", "太原", "华北"), ("内蒙古自治区", "呼和浩特", "华北"),
    ("辽宁省", "沈阳", "东北"), ("吉林省", "长春", "东北"), ("黑龙江省", "哈尔滨", "东北"),
    ("上海市", "上海", "华东"), ("江苏省", "南京", "华东"), ("浙江省", "杭州", "华东"),
    ("安徽省", "合肥", "华东"), ("福建省", "福州", "华东"), ("江西省", "南昌", "华东"),
    ("山东省", "济南", "华东"),
    ("河南省", "郑州", "华中"), ("湖北省", "武汉", "华中"), ("湖南省", "长沙", "华中"),
    ("广东省", "广州", "华南"), ("广西壮族自治区", "南宁", "华南"), ("海南省", "海口", "华南"),
    ("重庆市", "重庆", "西南"), ("四川省", "成都", "西南"), ("贵州省", "贵阳", "西南"),
    ("云南省", "昆明", "西南"), ("西藏自治区", "拉萨", "西南"),
    ("陕西省", "西安", "西北"), ("甘肃省", "兰州", "西北"), ("青海省", "西宁", "西北"),
    ("宁夏回族自治区", "银川", "西北"), ("新疆维吾尔自治区", "乌鲁木齐", "西北"),
    ("香港特别行政区", "香港", "华南"), ("澳门特别行政区", "澳门", "华南"),
    ("台湾省", "台北", "华东"),
]

COUNTRIES = [
    ("日本", "东京", "亚洲"), ("韩国", "首尔", "亚洲"), ("印度", "新德里", "亚洲"),
    ("泰国", "曼谷", "亚洲"), ("越南", "河内", "亚洲"), ("新加坡", "新加坡", "亚洲"),
    ("美国", "华盛顿", "北美洲"), ("加拿大", "渥太华", "北美洲"), ("墨西哥", "墨西哥城", "北美洲"),
    ("巴西", "巴西利亚", "南美洲"), ("阿根廷", "布宜诺斯艾利斯", "南美洲"),
    ("英国", "伦敦", "欧洲"), ("法国", "巴黎", "欧洲"), ("德国", "柏林", "欧洲"),
    ("意大利", "罗马", "欧洲"), ("西班牙", "马德里", "欧洲"), ("俄罗斯", "莫斯科", "欧洲"),
    ("澳大利亚", "堪培拉", "大洋洲"), ("新西兰", "惠灵顿", "大洋洲"),
    ("埃及", "开罗", "非洲"), ("南非", "比勒陀利亚", "非洲"), ("肯尼亚", "内罗毕", "非洲"),
]

UNITS = [
    ("1公里", "1000米"), ("1米", "100厘米"), ("1厘米", "10毫米"),
    ("1吨", "1000千克"), ("1千克", "1000克"), ("1斤", "500克"),
    ("1升", "1000毫升"), ("1小时", "60分钟"), ("1分钟", "60秒"),
    ("1平方米", "10000平方厘米"), ("1公顷", "10000平方米"),
]

ANIMALS = [
    ("大熊猫", "竹子", "中国西南山区"), ("老虎", "肉类", "森林"),
    ("大象", "草和树叶", "非洲和亚洲"), ("长颈鹿", "树叶", "非洲草原"),
    ("企鹅", "鱼和虾", "南极"), ("鲸鱼", "浮游生物和小鱼", "海洋"),
    ("蜜蜂", "花蜜", "花丛"), ("蝴蝶", "花蜜", "花园"),
    ("青蛙", "昆虫", "池塘和水田"), ("燕子", "昆虫", "屋檐下筑巢"),
]

DAILY_DIALOGUES = [
    ("中午吃什么？", ["去楼下那家面馆吧，我想吃牛肉面。", "要不点个外卖，吃米饭和青菜。", "食堂今天有红烧肉，去吃食堂吧。"]),
    ("今天天气怎么样？", ["天气预报说今天多云，最高二十度。", "外面有点冷，出门记得穿外套。", "下午可能有雨，带把伞吧。"]),
    ("你几点起床？", ["我一般七点起床，八点出门。", "工作日六点半起，周末睡到九点。", "早上七点半起床，然后吃早饭。"]),
    ("怎么去上班？", ["坐地铁，四十分钟左右。", "骑电动车，二十多分钟。", "先坐公交再换地铁。"]),
    ("周末干什么？", ["在家休息，看看电视。", "带孩子去公园玩。", "去超市买点东西，做顿饭。"]),
    ("这个多少钱？", ["十二块五一斤。", "一共三十八块。", "打折，比平时便宜五块。"]),
    ("你住哪里？", ["我住在城东，离公司不远。", "在小区里租的房子，两室一厅。", "住学校宿舍。"]),
    ("孩子上学怎么办？", ["就近入学，走路十分钟。", "坐校车，早上七点来接。", "我每天送他去学校。"]),
]

TEMPLATES_QA = [
    "问：{q}？\n答：{a}。",
    "问题：{q}？\n回答：{a}。",
    "有人问{q}？答案是：{a}。",
    "{q}？{a}。",
    "{q}？这个问题的答案是{a}。",
]
TEMPLATES_DECL = [
    "{q}，{a}。",
    "常识：{q}？{a}。",
    "{q}？{a}。{extra}",
    "在日常生活中，{q}？{a}。",
]
TEMPLATES_DIALOGUE = [
    "小朋友问：{q}？\n大人回答：{a}。",
    "学生问老师：{q}？\n老师说：{a}。",
    "甲：{q}？\n乙：{a}。",
]


def gen_facts(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for bucket, cat, q, a, extra in FACTS:
        out.append((bucket, "fact", rng.choice(TEMPLATES_QA).format(q=q, a=a)))
        out.append((bucket, "fact", rng.choice(TEMPLATES_DECL).format(q=q, a=a, extra=extra)))
        out.append((bucket, "fact", rng.choice(TEMPLATES_DIALOGUE).format(q=q, a=a)))
        if extra:
            out.append((bucket, "fact", f"{extra}。"))
    return out


def gen_geo(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for prov, cap, region in PROVINCES:
        out.append(("T1", "geo", f"{prov}的省会是{cap}。"))
        out.append(("T1", "geo", f"问：{prov}的省会在哪里？\n答：{cap}。"))
        out.append(("T1", "geo", f"{prov}位于中国{region}地区，省会是{cap}。"))
    for country, cap, cont in COUNTRIES:
        out.append(("T3", "geo", f"{country}的首都是{cap}。"))
        out.append(("T3", "geo", f"问：{country}的首都是哪座城市？\n答：{cap}。{country}位于{cont}。"))
    return out


def gen_units(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for a, b in UNITS:
        out.append(("T1", "unit", f"{a}等于{b}。"))
        out.append(("T1", "unit", f"问：{a}等于多少？\n答：{b}。"))
        out.append(("T1", "unit", f"换算：{a}＝{b}。"))
    return out


def gen_animals(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for animal, food, habitat in ANIMALS:
        out.append(("T1", "animal", f"{animal}主要生活在{habitat}，吃{food}。"))
        out.append(("T1", "animal", f"问：{animal}吃什么？\n答：{animal}主要吃{food}。"))
    return out


def gen_dialogues(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for q, answers in DAILY_DIALOGUES:
        for a in answers:
            out.append(("T0", "dialogue", f"A：{q}\nB：{a}"))
            out.append(("T0", "dialogue", f"甲：{q}\n乙：{a}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/synth.jsonl.gz")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.seed)

    docs = gen_facts(rng) + gen_geo(rng) + gen_units(rng) + gen_animals(rng) + gen_dialogues(rng)
    rng.shuffle(docs)

    stats = {}
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for bucket, source, text in docs:
            f.write(json.dumps({"text": text, "bucket": bucket, "source": "synth_" + source},
                               ensure_ascii=False) + "\n")
            stats[bucket] = stats.get(bucket, 0) + 1
    chars = sum(len(t) for _, _, t in docs)
    print(json.dumps({"docs": len(docs), "chars": chars, "buckets": stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
