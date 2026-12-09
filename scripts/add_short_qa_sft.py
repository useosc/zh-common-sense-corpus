"""Add curated short-answer common-sense QA (capitals, units, directions, seasons)."""
from __future__ import annotations

import json
import random

import pandas as pd

CAPITALS = {
    "中国": "北京", "日本": "东京", "韩国": "首尔", "法国": "巴黎", "德国": "柏林",
    "英国": "伦敦", "意大利": "罗马", "西班牙": "马德里", "俄罗斯": "莫斯科",
    "美国": "华盛顿", "加拿大": "渥太华", "澳大利亚": "堪培拉", "印度": "新德里",
    "巴西": "巴西利亚", "埃及": "开罗", "泰国": "曼谷", "越南": "河内",
    "新加坡": "新加坡", "马来西亚": "吉隆坡", "阿根廷": "布宜诺斯艾利斯",
}

PROV_CAPITALS = {
    "河北": "石家庄", "山西": "太原", "辽宁": "沈阳", "吉林": "长春", "黑龙江": "哈尔滨",
    "江苏": "南京", "浙江": "杭州", "安徽": "合肥", "福建": "福州", "江西": "南昌",
    "山东": "济南", "河南": "郑州", "湖北": "武汉", "湖南": "长沙", "广东": "广州",
    "海南": "海口", "四川": "成都", "贵州": "贵阳", "云南": "昆明", "陕西": "西安",
    "甘肃": "兰州", "青海": "西宁", "台湾": "台北", "内蒙古": "呼和浩特",
    "广西": "南宁", "西藏": "拉萨", "宁夏": "银川", "新疆": "乌鲁木齐",
}

FACTS = [
    ("一年有几个月", "12个月"),
    ("一年有多少天", "365天（闰年366天）"),
    ("一个星期有几天", "7天"),
    ("一天有多少小时", "24小时"),
    ("一小时有多少分钟", "60分钟"),
    ("一分钟有多少秒", "60秒"),
    ("水在标准大气压下的沸点", "100℃"),
    ("水在标准大气压下的凝固点", "0℃"),
    ("太阳从哪边升起", "东边"),
    ("太阳从哪边落下", "西边"),
    ("地球围绕什么转", "太阳"),
    ("月亮围绕什么转", "地球"),
    ("天空为什么是蓝色的", "阳光被大气散射，蓝光散射更强"),
    ("一年有几个季节", "四个：春夏秋冬"),
    ("中国的陆地面积约多少", "约960万平方公里"),
    ("世界上人口最多的大洲", "亚洲"),
    ("世界上最大的洋", "太平洋"),
    ("世界上最高的山峰", "珠穆朗玛峰"),
    ("世界上最大的沙漠", "撒哈拉沙漠"),
    ("中国最长的河", "长江"),
    ("中国第二长的河", "黄河"),
    ("人体最大的器官", "皮肤"),
    ("成年人有多少颗牙齿", "28到32颗"),
    ("正常人的体温约", "36到37摄氏度"),
    ("一公斤等于多少克", "1000克"),
    ("一米等于多少厘米", "100厘米"),
    ("一公里等于多少米", "1000米"),
    ("一天中气温最高的时候", "下午两三点左右"),
    ("彩虹有几种颜色", "七种"),
    ("熊猫主要吃什么", "竹子"),
]

QUESTION_PREFIX = ["", "请问", "你知道", "告诉我"]
QUESTION_SUFFIX = ["？", "呢？", "?"]


def main():
    rows = []

    def add(q, a):
        rows.append({"messages": json.dumps([["user", q], ["assistant", a]], ensure_ascii=False),
                     "n_turns": 2, "source": "short_qa"})

    for country, cap in CAPITALS.items():
        for q in [f"{country}的首都是哪里", f"{country}的首都是什么", f"{country}首都在哪"]:
            add(q, cap)
    for prov, cap in PROV_CAPITALS.items():
        for q in [f"{prov}的省会是哪里", f"{prov}的省会是哪个城市"]:
            add(q, cap)
    for q0, a in FACTS:
        for p in QUESTION_PREFIX:
            for s in QUESTION_SUFFIX:
                add(p + q0 + s, a)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["messages"])
    print("short_qa rows", len(df))

    train = pd.read_parquet("data/sft_clean/train-00000.parquet")
    merged = pd.concat([train, df], ignore_index=True)
    merged.to_parquet("data/sft_clean/train-00000.parquet", index=False)
    print("merged rows", len(merged), "short_qa share", f"{len(df)/len(merged):.2%}")


if __name__ == "__main__":
    main()
