"""Fuzzy Mandarin Pinyin wake-word matching and ASR text correction helpers.

Uses `pypinyin` automatically when installed (full 20k+ CJK coverage), and falls back to
a built-in common-character pinyin table so hot-deployed containers work even before
installing extra packages.
"""

from __future__ import annotations

import re
from functools import lru_cache

try:
    from pypinyin import Style as _PinyinStyle  # type: ignore[import-untyped]
    from pypinyin import lazy_pinyin as _lazy_pinyin  # type: ignore[import-untyped]

    HAS_PYPINYIN = True
except ModuleNotFoundError:
    _PinyinStyle = None
    _lazy_pinyin = None
    HAS_PYPINYIN = False


# Compact built-in fallback pinyin table (pinyin -> characters) covering common wake-word
# syllables, anime/game names, and frequent Chinese spoken characters.
_FALLBACK_GROUPS: dict[str, str] = {
    "a": "阿啊呀吖腌",
    "ai": "爱艾埃哀矮挨哎唉",
    "an": "安暗按案岸俺",
    "ao": "奥傲熬澳",
    "ba": "吧把八爸巴拔罢霸",
    "bai": "白百败摆拜柏",
    "ban": "班半办板版搬伴",
    "bang": "帮棒榜绑旁",
    "bao": "包保报宝抱爆暴薄",
    "bei": "被北备背杯悲倍贝",
    "ben": "本奔笨苯",
    "bi": "比必闭毕笔币避鼻碧逼",
    "bian": "边变便遍编辩辨",
    "biao": "表标飙镖",
    "bie": "别憋瘪",
    "bin": "宾滨彬斌",
    "bing": "并病冰兵饼",
    "bo": "波播博伯脖泊驳",
    "bu": "不步部布补捕怖",
    "ca": "擦嚓",
    "cai": "才菜采彩猜财踩裁",
    "can": "参残惨餐灿",
    "cang": "藏仓苍沧",
    "cao": "草操槽曹",
    "ce": "测策册侧厕",
    "ceng": "曾层蹭",
    "cha": "查差茶插察叉刹",
    "chai": "拆柴差",
    "chan": "产单禅缠铲馋",
    "chang": "长常场唱厂肠尝畅",
    "chao": "超朝吵抄炒潮嘲",
    "che": "车彻撤扯澈",
    "chen": "陈沉尘晨称臣趁衬",
    "cheng": "成城程承称乘诚撑橙",
    "chi": "吃持池迟尺赤齿斥翅痴",
    "chong": "重充冲虫崇宠",
    "chou": "抽愁臭丑筹仇",
    "chu": "出初处除楚触储厨础",
    "chuan": "传穿船川串喘",
    "chuang": "创窗床闯",
    "chui": "吹垂锤",
    "chun": "春纯唇蠢",
    "ci": "次此词辞磁刺慈瓷",
    "cong": "从聪匆丛葱",
    "cu": "粗促醋簇",
    "cuan": "窜篡",
    "cui": "催脆翠摧",
    "cun": "存村寸",
    "cuo": "错措挫搓",
    "da": "大打达答搭哒",
    "dai": "带代待袋戴呆贷逮",
    "dan": "但单弹担淡蛋胆丹诞",
    "dang": "当党档挡荡",
    "dao": "到道导倒岛刀盗稻悼",
    "de": "的得德底",
    "deng": "等灯登邓瞪",
    "di": "地第低底敌帝弟递滴迪蒂抵",
    "dian": "点电店典垫颠殿淀",
    "diao": "调掉吊雕钓",
    "die": "跌叠爹碟蝶",
    "ding": "定顶订丁盯钉鼎",
    "diu": "丢",
    "dong": "动东懂冬洞冻董",
    "dou": "都斗豆抖逗兜",
    "du": "度都读独毒督堵肚赌渡杜",
    "duan": "段短断端锻",
    "dui": "对队堆兑",
    "dun": "顿盾蹲钝炖吨",
    "duo": "多朵躲夺堕剁",
    "e": "额恶饿鹅俄哦扼",
    "ei": "诶欸",
    "en": "恩嗯",
    "er": "而二儿尔耳饵",
    "fa": "发法罚乏伐阀",
    "fan": "反翻饭犯范繁烦凡返泛",
    "fang": "方放房防访仿芳妨",
    "fei": "非飞费肥废肺菲妃沸",
    "fen": "分份粉纷奋愤芬氛",
    "feng": "风封丰峰疯锋缝凤奉",
    "fo": "佛",
    "fou": "否",
    "fu": "服复副付富负父夫妇福附府符扶浮幅肤腐抚辅覆",
    "ga": "嘎尬",
    "gai": "该改盖概钙",
    "gan": "感干敢赶甘肝杆",
    "gang": "刚钢港纲岗杠",
    "gao": "高告搞稿糕膏",
    "ge": "个各歌格哥割隔阁葛鸽",
    "gei": "给",
    "gen": "跟根",
    "geng": "更耕梗",
    "gong": "工公功共攻供宫贡弓躬",
    "gou": "够构购狗勾沟钩",
    "gu": "古故顾固股鼓骨谷孤估姑雇",
    "gua": "挂瓜刮寡",
    "guai": "怪乖拐",
    "guan": "关管观官馆惯冠贯灌",
    "guang": "光广逛",
    "gui": "规贵归鬼柜轨桂跪龟",
    "gun": "滚棍",
    "guo": "国过果锅郭裹",
    "ha": "哈蛤",
    "hai": "还海害孩咳嗨骇",
    "han": "汉喊含寒汗韩旱涵",
    "hang": "行航杭巷",
    "hao": "好号毫豪耗浩郝",
    "he": "和合河何喝核盒荷贺赫",
    "hei": "黑嘿",
    "hen": "很恨狠痕",
    "heng": "横衡恒哼",
    "hong": "红洪宏虹轰烘弘",
    "hou": "后候厚猴喉吼",
    "hu": "呼护互户湖虎胡忽糊狐弧壶",
    "hua": "话化花画划华滑哗",
    "huai": "坏怀淮",
    "huan": "换欢还环缓患幻唤",
    "huang": "黄皇慌荒晃谎煌",
    "hui": "会回挥灰汇毁恢慧惠辉悔绘",
    "hun": "混婚魂昏浑",
    "huo": "活火或货获伙祸霍",
    "ji": "机及级极记几计给际基技集既击激济寄寂绩季剂鸡积吉疾急挤忌",
    "jia": "家加假价架驾佳嘉夹甲贾嫁",
    "jian": "见间件建简坚减检渐剑健监尖肩兼践鉴键",
    "jiang": "将讲江降奖姜僵酱",
    "jiao": "教交叫觉较角脚焦胶骄娇浇缴",
    "jie": "接解界结节姐借介街截杰阶洁届戒劫",
    "jin": "进今金近紧仅尽禁斤筋劲浸锦",
    "jing": "经精京静境景警竟镜净竞敬径惊井晶",
    "jiong": "窘炯",
    "jiu": "就九久酒救究旧纠舅",
    "ju": "局举具据句居聚剧拒巨距俱拘菊",
    "juan": "卷捐圈倦",
    "jue": "决觉绝掘爵",
    "jun": "军均君俊菌",
    "ka": "卡咖喀",
    "kai": "开凯慨",
    "kan": "看刊砍堪勘",
    "kang": "抗康慷",
    "kao": "考靠烤拷",
    "ke": "可科克客刻课颗渴壳咳坷",
    "ken": "肯恳啃",
    "keng": "坑",
    "kong": "空控恐孔",
    "kou": "口扣抠",
    "ku": "苦哭库酷裤枯",
    "kua": "夸跨垮",
    "kuai": "快块筷会",
    "kuan": "宽款",
    "kuang": "况狂矿框旷",
    "kui": "亏愧溃窥",
    "kun": "困昆坤捆",
    "kuo": "扩括阔",
    "la": "拉啦辣落垃圾蜡",
    "lai": "来赖莱",
    "lan": "蓝兰览栏烂懒拦篮",
    "lang": "浪狼朗廊",
    "lao": "老劳牢捞姥涝",
    "le": "了乐勒",
    "lei": "类累雷泪蕾垒",
    "leng": "冷愣棱",
    "li": "里理力立利离历例李礼丽励梨粒璃莉黎栗厉",
    "lia": "俩",
    "lian": "连联练脸恋链怜廉莲",
    "liang": "两量亮良凉粮梁辆谅",
    "liao": "了料聊疗辽寥",
    "lie": "列烈裂猎劣",
    "lin": "林临邻淋琳霖",
    "ling": "领令另零灵龄凌铃陵玲",
    "liu": "流留六刘柳溜硫",
    "long": "龙隆笼拢聋",
    "lou": "楼漏露搂",
    "lu": "路录陆露鲁鹿卢炉芦颅",
    "lv": "律率绿旅虑滤铝驴",
    "luan": "乱卵",
    "lue": "略掠",
    "lun": "论轮伦沦",
    "luo": "洛落罗逻螺裸萝络骆锣",
    "ma": "吗妈马码骂麻嘛玛",
    "mai": "买麦卖脉迈埋",
    "man": "满慢漫曼蛮瞒",
    "mang": "忙盲茫芒",
    "mao": "毛猫贸冒帽貌矛茅",
    "me": "么",
    "mei": "没每美妹媒煤梅眉枚魅",
    "men": "们门闷",
    "meng": "梦猛盟蒙萌孟",
    "mi": "米密秘迷弥蜜谜觅",
    "mian": "面免棉眠绵勉",
    "miao": "秒妙描苗庙瞄",
    "mie": "灭蔑",
    "min": "民敏悯皿",
    "ming": "明名命鸣铭冥",
    "miu": "谬",
    "mo": "模魔莫末默磨摸墨膜陌",
    "mou": "某谋",
    "mu": "目木母幕牧墓慕穆",
    "na": "那拿哪纳娜呐",
    "nai": "奶耐乃奈",
    "nan": "南难男暖",
    "nang": "囊",
    "nao": "脑闹恼",
    "ne": "呢呐",
    "nei": "内那哪",
    "nen": "嫩",
    "neng": "能",
    "ni": "你尼泥逆拟腻妮匿",
    "nian": "年念粘碾",
    "niang": "娘酿",
    "niao": "鸟尿",
    "nie": "捏孽",
    "nin": "您",
    "ning": "宁凝拧柠",
    "niu": "牛扭纽",
    "nong": "农浓弄",
    "nu": "怒努奴",
    "nv": "女",
    "nuan": "暖",
    "nue": "虐",
    "nuo": "诺挪糯",
    "o": "哦噢喔",
    "ou": "欧偶鸥殴呕藕讴",
    "pa": "怕爬帕趴啪",
    "pai": "派排拍牌徘",
    "pan": "判盘盼攀叛潘",
    "pang": "旁胖庞",
    "pao": "跑炮泡抛袍",
    "pei": "配培赔陪佩",
    "pen": "喷盆",
    "peng": "朋碰彭棚膨捧烹",
    "pi": "批皮疲脾匹屁辟披劈",
    "pian": "片偏骗篇便",
    "piao": "票漂飘",
    "pie": "撇瞥",
    "pin": "品拼贫频聘",
    "ping": "平评瓶屏凭萍坪",
    "po": "破迫坡颇婆泼魄",
    "pou": "剖",
    "pu": "普铺扑谱朴葡瀑",
    "qi": "起其期气七器奇齐企启弃妻骑棋欺泣漆琪琦岐溪凄",
    "qia": "恰卡掐",
    "qian": "前千钱签浅欠迁牵潜谦铅",
    "qiang": "强抢墙枪腔",
    "qiao": "桥巧敲悄瞧乔翘",
    "qie": "切且窃怯",
    "qin": "亲侵勤琴禽钦寝",
    "qing": "情请清轻青庆倾晴氢卿",
    "qiong": "穷琼",
    "qiu": "求球秋丘囚",
    "qu": "去区取曲趣驱趋渠屈躯",
    "quan": "全权圈劝泉拳犬",
    "que": "却确缺雀",
    "qun": "群裙",
    "ran": "然燃染",
    "rang": "让嚷壤",
    "rao": "绕扰饶",
    "re": "热惹",
    "ren": "人认任忍仁刃韧",
    "reng": "仍扔",
    "ri": "日",
    "rong": "容融荣绒熔",
    "rou": "肉柔揉",
    "ru": "如入乳辱儒",
    "ruan": "软阮",
    "rui": "瑞锐睿",
    "run": "润闰",
    "ruo": "若弱",
    "sa": "萨撒洒",
    "sai": "赛塞腮",
    "san": "三散伞",
    "sang": "丧桑嗓",
    "sao": "扫骚嫂",
    "se": "色涩瑟",
    "sen": "森",
    "seng": "僧",
    "sha": "杀沙傻啥纱刹",
    "shai": "晒筛",
    "shan": "山善闪删扇衫杉珊",
    "shang": "上商伤赏尚晌",
    "shao": "少烧稍哨绍邵",
    "she": "社设射涉舍蛇摄奢",
    "shei": "谁",
    "shen": "什身深神审申甚伸沈慎肾渗",
    "sheng": "生声胜省升圣盛剩绳牲",
    "shi": "是时十使事实市世师室式试视势示识士始石失食史诗施湿适释饰狮誓逝驶",
    "shou": "手受收首守售授瘦兽寿",
    "shu": "书数术属树输束熟舒殊疏叔鼠薯署",
    "shua": "刷耍",
    "shuai": "率帅衰摔甩",
    "shuan": "栓拴",
    "shuang": "双爽霜",
    "shui": "水谁睡税",
    "shun": "顺瞬吮",
    "shuo": "说硕烁",
    "si": "四思死斯司私丝似寺撕饲",
    "song": "送松宋颂耸讼",
    "sou": "搜艘嗽",
    "su": "素速诉苏宿俗肃塑",
    "suan": "算酸蒜",
    "sui": "虽随岁碎遂穗",
    "sun": "损孙笋",
    "suo": "所索缩锁唆",
    "ta": "他她它塔踏塌",
    "tai": "台太态抬泰胎汰",
    "tan": "谈探叹炭坦贪摊滩潭",
    "tang": "堂唐糖躺汤趟塘",
    "tao": "套讨逃陶涛桃掏",
    "te": "特",
    "teng": "疼腾藤",
    "ti": "体提题替梯踢啼惕",
    "tian": "天田添甜填",
    "tiao": "条调跳挑",
    "tie": "铁贴帖",
    "ting": "听停挺厅庭亭廷",
    "tong": "同通统痛童铜筒",
    "tou": "头投透偷",
    "tu": "图土突途徒涂吐兔屠",
    "tuan": "团湍",
    "tui": "推退腿颓",
    "tun": "吞屯臀",
    "tuo": "托脱拖妥拓椭",
    "wa": "挖瓦娃哇蛙袜",
    "wai": "外歪",
    "wan": "完万晚玩湾弯碗顽挽丸",
    "wang": "王望网往忘亡旺汪",
    "wei": "为位委微未围维威伟味危卫尾喂伪唯畏慰胃魏",
    "wen": "问文闻稳温吻蚊纹",
    "weng": "翁嗡",
    "wo": "我握窝卧沃涡",
    "wu": "无五物务武午舞误屋污乌吴悟雾伍勿巫",
    "xi": "西系息希习喜戏细吸席洗惜袭稀析溪膝夕悉熙昔曦汐",
    "xia": "下夏吓峡侠狭瞎虾霞",
    "xian": "先现线县限显险献鲜闲仙贤嫌弦衔",
    "xiang": "想向象像项响乡相香享箱详祥翔",
    "xiao": "小笑消效校晓销肖削啸宵潇",
    "xie": "些写协鞋谢械泄邪斜歇携谐蟹",
    "xin": "心新信辛欣薪芯锌",
    "xing": "行性形星兴型醒姓幸刑杏",
    "xiong": "兄胸雄凶熊",
    "xiu": "修休秀袖臭羞朽",
    "xu": "需许续须序虚徐蓄叙绪旭",
    "xuan": "选宣旋悬玄轩喧",
    "xue": "学血雪削穴靴",
    "xun": "训迅寻询巡循旬勋",
    "ya": "亚压呀牙雅押鸦鸭哑芽",
    "yan": "言眼研演严验沿烟颜盐岩延掩宴艳燕咽",
    "yang": "样阳养扬洋央羊氧仰痒",
    "yao": "要药摇腰遥咬邀耀妖姚",
    "ye": "也业夜野叶爷页液耶",
    "yi": "一以已意议义医易移依异遗仪艺亿益忆亦译疑宜翼乙伊椅役抑",
    "yin": "因音引银印饮阴隐姻吟",
    "ying": "应影营英硬迎映赢盈鹰樱",
    "yo": "哟",
    "yong": "用永拥勇涌庸泳",
    "you": "有又由友游右优油邮犹诱幼幽悠",
    "yu": "于与语育遇预余域鱼雨宇玉羽御欲愈狱娱愚喻郁",
    "yuan": "元原员院远愿源园圆缘援冤怨",
    "yue": "月越约阅跃乐岳悦粤",
    "yun": "运云允韵晕孕匀",
    "za": "杂砸咋",
    "zai": "在再载灾栽宰",
    "zan": "咱赞暂攒",
    "zang": "脏葬藏",
    "zao": "早造遭噪灶燥皂枣",
    "ze": "则责择泽",
    "zei": "贼",
    "zen": "怎",
    "zeng": "增曾赠",
    "zha": "炸扎查渣闸眨",
    "zhai": "债窄摘宅斋",
    "zhan": "战展站占斩暂沾粘湛",
    "zhang": "长张章掌涨丈障账仗帐",
    "zhao": "找照招赵召朝兆罩爪",
    "zhe": "这着者折哲遮蔗",
    "zhen": "真阵镇振针珍诊震侦枕",
    "zheng": "正政整争证征症郑挣蒸",
    "zhi": "之只知制直治指至志职值质致止执置支纸智枝植址脂织秩",
    "zhong": "中重种众终钟忠肿仲",
    "zhou": "周州洲昼舟轴皱粥",
    "zhu": "主住注助著筑猪珠诸竹逐祝柱驻煮嘱",
    "zhua": "抓爪",
    "zhuai": "拽",
    "zhuan": "转专传赚砖撰",
    "zhuang": "装状撞壮庄妆桩",
    "zhui": "追坠缀锥",
    "zhun": "准",
    "zhuo": "着桌捉卓拙酌",
    "zi": "自子字资紫仔姿滋籽",
    "zong": "总宗综棕纵踪",
    "zou": "走奏揍",
    "zu": "组族足祖阻租卒",
    "zuan": "钻",
    "zui": "最罪嘴醉",
    "zun": "尊遵",
    "zuo": "做作坐座左昨佐",
}

_FALLBACK_CHAR_MAP: dict[str, str] = {}
for _py, _chars in _FALLBACK_GROUPS.items():
    for _ch in _chars:
        _FALLBACK_CHAR_MAP.setdefault(_ch, _py)


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


@lru_cache(maxsize=4096)
def char_to_pinyin(ch: str) -> str:
    """Convert a single character to lowercase toneless pinyin (or lowercase ASCII)."""
    if not ch:
        return ""
    if is_cjk(ch):
        if HAS_PYPINYIN and _lazy_pinyin is not None and _PinyinStyle is not None:
            res = _lazy_pinyin(ch, style=_PinyinStyle.NORMAL)
            if res and res[0]:
                return res[0].lower().replace("ü", "v")
        return _FALLBACK_CHAR_MAP.get(ch, ch)
    return ch.lower()


def normalize_fuzzy_pinyin(syllable: str) -> str:
    """Fold common Mandarin ASR initial/final confusions (l/n/r, z/zh, c/ch, s/sh, in/ing, en/eng)."""
    s = (syllable or "").strip().lower().replace("ü", "v")
    if not s or not s.isascii():
        return s
    # Flat vs retroflex initials
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    # l / n / r onset confusion (e.g. 洛 luo <-> 诺 nuo <-> 若 ruo)
    if s.startswith(("n", "r")) and len(s) >= 2:
        s = "l" + s[1:]
    # Front vs back nasal finals (in/ing, en/eng)
    if s.endswith("ing"):
        s = s[:-1]
    elif s.endswith("eng"):
        s = s[:-1]
    return s


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _pinyin_window_matches(win_syllables: list[str], wake_syllables: list[str]) -> bool:
    n = len(wake_syllables)
    if len(win_syllables) != n or n < 2:
        return False

    exact_or_fuzzy = 0
    near_matches = 0
    for ws, ts in zip(win_syllables, wake_syllables):
        if ws == ts:
            exact_or_fuzzy += 1
            continue
        # Allow edit-distance-1 fallback (or same normalized initial + distance <= 2) on ASCII pinyin
        if ws.isascii() and ts.isascii():
            dist = _edit_distance(ws, ts)
            if dist <= 1 or (dist <= 2 and ws[0] == ts[0]):
                near_matches += 1
                continue
        return False

    if n == 2:
        # 2-syllable wake words (e.g. 小欧): require exact fuzzy-pinyin match on both syllables
        return exact_or_fuzzy == 2

    # 3+ syllable wake words (e.g. 洛琪希): allow at most 1 syllable with pinyin edit distance <= 1
    return exact_or_fuzzy >= (n - 1) and (exact_or_fuzzy + near_matches) == n


def apply_asr_corrections(text: str, corrections: dict[str, str]) -> str:
    """Apply user-defined ASR replacement rules (longest wrong-phrase first)."""
    result = text or ""
    if not result or not corrections:
        return result

    ordered = sorted(
        ((k.strip(), v.strip()) for k, v in corrections.items() if k.strip() and v.strip()),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for wrong, right in ordered:
        if wrong.isascii():
            result = re.sub(re.escape(wrong), right, result, flags=re.IGNORECASE)
        else:
            result = result.replace(wrong, right)
    return result


def extract_after_wake_word(
    cleaned: str,
    wake_words: list[str],
    *,
    max_prefix_chars: int = 6,
) -> tuple[str | None, str, str]:
    """Match a wake word near the start of `cleaned` via exact, space-tolerant, or fuzzy pinyin match.

    Returns `(remainder_or_None, matched_wake_word, match_mode)`.
    """
    if not cleaned or not wake_words:
        return None, "", ""

    strip_punct = " ，,。！？!?:：~～"
    lower = cleaned.lower()

    # 1. Exact substring near start
    for wake in wake_words:
        w_low = wake.lower()
        idx = lower.find(w_low)
        if idx != -1 and idx <= max_prefix_chars:
            return cleaned[idx + len(wake) :].lstrip(strip_punct).strip(), wake, "exact"

    # Build compact (non-space) character index map
    compact_chars: list[str] = []
    orig_indices: list[int] = []
    for pos, ch in enumerate(cleaned):
        if ch.isspace():
            continue
        compact_chars.append(ch)
        orig_indices.append(pos)
    compact_low = "".join(ch.lower() for ch in compact_chars)

    # 2. Space-tolerant exact match (e.g. "洛 琪 希 你好")
    for wake in wake_words:
        w_compact = "".join(ch.lower() for ch in wake if not ch.isspace())
        if not w_compact:
            continue
        c_idx = compact_low.find(w_compact)
        if c_idx != -1 and c_idx <= max_prefix_chars:
            end_pos = orig_indices[c_idx + len(w_compact) - 1] + 1
            return cleaned[end_pos:].lstrip(strip_punct).strip(), wake, "compact"

    # 3. Mandarin fuzzy-pinyin match (homophones + l/n/r, z/zh, c/ch, s/sh, in/ing, en/eng)
    # Strip leading punctuation from search window for syllable alignment
    alpha_chars: list[str] = []
    alpha_orig_indices: list[int] = []
    for pos, ch in enumerate(cleaned):
        if is_cjk(ch) or ch.isalnum():
            alpha_chars.append(ch)
            alpha_orig_indices.append(pos)

    if len(alpha_chars) < 2:
        return None, "", ""

    text_syllables = [normalize_fuzzy_pinyin(char_to_pinyin(ch)) for ch in alpha_chars]

    for wake in wake_words:
        wake_chars = [ch for ch in wake if is_cjk(ch) or ch.isalnum()]
        # Only run pinyin matching for Chinese wake words of >= 2 characters
        if len(wake_chars) < 2 or not any(is_cjk(ch) for ch in wake_chars):
            continue
        wake_syllables = [normalize_fuzzy_pinyin(char_to_pinyin(ch)) for ch in wake_chars]
        w_len = len(wake_syllables)
        max_start = min(max_prefix_chars, len(text_syllables) - w_len)
        for start in range(0, max_start + 1):
            win = text_syllables[start : start + w_len]
            if _pinyin_window_matches(win, wake_syllables):
                end_pos = alpha_orig_indices[start + w_len - 1] + 1
                return cleaned[end_pos:].lstrip(strip_punct).strip(), wake, "pinyin"

    return None, "", ""
