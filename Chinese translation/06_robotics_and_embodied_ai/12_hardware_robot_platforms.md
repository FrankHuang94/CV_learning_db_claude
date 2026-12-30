# 硬件与机器人平台

> **英文原文：** [cv-knowledge-base/06_robotics_and_embodied_ai/12_hardware_robot_platforms.md](../../cv-knowledge-base/06_robotics_and_embodied_ai/12_hardware_robot_platforms.md)（本中文版供参考，内容以英文原文为准）

> **最后更新：** 2026年12月
> **难度级别：** 高级
> **相关章节：**
> - [具身智能概述与路线图](./00_overview_roadmap.md)
> - [机器人感知](./08_perception_for_robotics.md)
> - [VLA 模型](./01_vla_models.md)
> - [优缺点与路线图](./07_pros_cons_roadmaps.md)

> **🆕 2026年12月更新：**
> - **按官方页面更正规格：** Boston Dynamics 现已公布 Atlas 数据（190 cm、90 kg、56 自由度），Figure 列出了 Figure 03（173 cm、61 kg、20 kg 负载），宇树列出 H2 售价 \$29,900、R1 售价 \$4,900 起。搬运 100,000 个周转箱的纪录属于上一代 Digit，而非尚未出货的 Digit 5。
> - **公开市场：** 宇树在上海上市（8 月 19 日），Agility 在纳斯达克上市（11 月 5 日），成为首家在美国上市的纯人形机器人厂商。据报道，Physical Intelligence 以 \$20.6B 估值融资约 \$1.5B。
> - **双向贸易壁垒：** 美国 FCC 不再为新的外国制造人形机器人授予设备授权（7 月 28 日）；中国对部分足式机器人及相关技术实行出口许可（12 月 29 日起）。
> - **产量与使用：** 前九个月全球出货超过 38,000 台，大部分来自中国。Tesla 在尚未发布 V3 的情况下开始 Optimus 早期生产；截至 12 月 28 日，1X 尚未宣布任何 NEO 交付。
> - 首个公开的工厂干预率：Atlas 在现代汽车工厂约每 20 分钟需要一次帮助。

> **2026年10月更新：**
> - 新平台：**Figure 03**（2025 年 10 月，为 Helix 和家庭场景打造；BotQ 工厂）、**宇树 H2** 与低价的**宇树 R1**、CES 2026 上展示的 **Boston Dynamics 电动 Atlas** 产品版、**优必选（UBTech）Walker S2**（自主换电）；更新了 Figure 02（试点结束后从 BMW 退役）、**1X NEO**（2025 年 10 月开放消费者预订，\$20k 或 \$499/月）以及 **Tesla Optimus**（2026 年 1 月宣布改造 Fremont 产线）的状态。
> - 新增**产业现状、融资与资本市场**一节：Figure 的 \$39B C 轮、Physical Intelligence 与 Skild AI 的融资、Apptronik 的 \$403M A 轮、宇树的科创板 IPO 进程、智元收购上市公司、现代汽车的 Atlas 部署计划。
> - 计算：Jetson Thor 全面上市（2025 年 8 月）以及端侧 VLA（Gemini Robotics On-Device 与 On-Device 2；可导出 TensorRT 的 GR00T N1.7）。
> - 新的开放问题：供应链风险（稀土磁体）、家用机器人中的遥操作辅助自主与隐私、人形机器人安全标准。
> - 新增 2026 年在这些本体上实现的全身控制里程碑：Figure 03 上的 **Helix 02**（2026 年 1 月；以单一学习型 System 0/1/2 技术栈完成平衡、运动与操作，其中 System 0 约 1 kHz），以及 **Gemini Robotics 2** 全身人形控制和 On-Device 2（2026 年 7 月，早期访问）。另补充了 Physical Intelligence 的 \$600M B 轮（估值 \$5.6B，2025 年 11 月），以及据报道 2026 年 3 月估值超过 \$11B 的融资洽谈。

---

## 概述

2024–2026 年的具身智能热潮，既是算法的故事，也同样是硬件的故事。低成本执行器、强大的边缘计算（Jetson Thor）与视觉-语言-动作模型的融合，催生了一波前所未有的人形机器人和机械臂平台浪潮，正从实验室里的新奇事物走向工厂试点。本文梳理本章其他部分所讨论的策略实际运行于其上的硬件基座，给出经核实的规格参数并明确标注信息披露的可信度——这是一种必要的规范，因为行业媒体中的大量“规格”数据来自厂商营销或第三方估计，而非公开发布的数据手册。

三大硬件趋势占据主导。第一，**转向电动准直驱（quasi-direct-drive, QDD）驱动**，以牺牲峰值力矩换取可反向驱动性、抗冲击性和透明的力控制——这些特性对接触丰富的操作和与人近距离安全协作至关重要。第二，**灵巧多指手**（16–24 自由度）正成为标配，因为 VLA 的灵巧性前沿（叠衣服、铰接物体操作）需要它们。第三，**边缘计算正追上模型规模**：NVIDIA 的 Jetson Thor（128 GB，Blackwell，最高约 2,070 FP4 TFLOPS）使数十亿参数的双系统 VLA 能够在机器人端推理，打通了 [VLA 模型](./01_vla_models.md)中的模型与执行它们的本体之间的闭环。

一个反复出现的主题是**披露差距**：研究级平台（宇树、Franka、Universal Robots）发布完整的数据手册，而旗舰人形机器人的厂商则隐瞒关键规格。这一情况在 2026 年有所缓解：Boston Dynamics 和 Figure 在官网公布了 Atlas 和 Figure 03 的主要参数，但价格、执行器细节和可靠性数据大多仍受保密协议（NDA）约束。以下规格均据此加以标注。

从 2025 年末开始，故事的主线从*原型机*转向了*产能与资本*：Figure 启用了 BotQ 工厂并发布 Figure 03，Boston Dynamics 展示了带有现代汽车部署计划的产品版 Atlas，1X 开放了 NEO 的消费者预订，Tesla 宣布将 Fremont 的整车产能改造用于 Optimus，而中国厂商（宇树、优必选、智元）正走向或已进入公开股票市场。到 2026 年 12 月，产量已不再是瓶颈——中国厂商每季度出货数千台——但大部分用于科研、娱乐和访客引导。工业部署仍处于试点阶段。在软件方面，2026 年为这些本体带来了学习型的**全身**控制：Figure 03 上的 Figure Helix 02（1 月）和 Google DeepMind 的 Gemini Robotics 2（7 月）都以单一学习型技术栈完成行走、平衡与操作，而不是在独立的运动控制器之上叠加一个上半身 VLA。

---

## 人形机器人平台

| 机器人 | 身高 | 体重 | 自由度 | 负载 | 速度 | 价格 | 状态（2025–26） |
|-------|--------|--------|-----|---------|-------|-------|------------------|
| Figure 02 | 168 cm | 70 kg | NDA（每只手 16） | 25 kg | 1.2 m/s | 约 \$150k（估计） | BMW Spartanburg 试点已完成；机队已退役 |
| Figure 03 | 173 cm | 61 kg | 60（据报道；每只手 20） | 20 kg | 1.2 m/s | NDA | 2026 年 7 月造出第 1,000 台；2026 年 6 月起在 BMW 从事零件排序；运行 Helix 2.5 |
| Tesla Optimus Gen 2 / V2.5 | 173 cm | 57 kg | 身体 28+，每只手 11–22 | 20 kg | 约 2.2 m/s | 目标约 \$20–30k | 2026 年 10 月起在 Fremont 早期生产 V3；V3 尚未公开发布 |
| 宇树 G1 | 127 cm | 35 kg | 43（含手） | 2–3 kg | 2 m/s | \$13.5k–\$73.9k | 量产（2025 年人形机器人出货 5,500+ 台）；G1+ 售价 \$15k 起（2026 年 9 月） |
| 宇树 H1 | 180 cm | 47 kg | 19（H1-2：27） | 30 kg | 3.3 m/s | \$99.9k | 研究 / 在售 |
| 宇树 H2 | 182 cm | 约 70 kg | 31（身体） | 每臂约 7 kg（峰值约 15） | NDA | \$29,900 | 在售；带灵巧手的 EDU 版需询价 |
| 宇树 R1 | 123 cm | 约 29 kg（AIR：约 27） | 26（AIR：20） | NDA | NDA | \$5,900（AIR：\$4,900） | 在售；最低价的完整人形机器人 |
| Boston Dynamics Atlas（产品版） | 190 cm | 90 kg | 56 | 峰值 50 kg / 持续 30 kg | NDA | 未披露 | 2026 年底在现代汽车完成第二次试点；路线图：2028 年起从事零件排序 |
| 优必选 Walker S2 | 约 176 cm（据报道） | NDA | 52（据报道） | 15 kg（据报道） | NDA | NDA | 自主换电；在中国开展工厂试点 |
| 优必选 Walker S3 | 174 cm | 59.3 kg | 51 | NDA | 约 2 m/s（据报道） | NDA | 2026 年 11 月 29 日发布；已投产 |
| Agility Digit（Digit 4 一代） | 175 cm | 76 kg | 16+ | 16 kg | 1.5 m/s | 约 \$250k | GXO 仓库（100k+ 周转箱）；Digit 5（负载 22.7 kg）计划 2027 年上半年开放早期访问 |
| Apptronik Apollo | 173 cm | 72.5 kg | NDA | 25 kg | NDA | NDA | Apollo 2 在两座 Mercedes-Benz 工厂开展零件配套试点（成功率 96%，Google 自报，2026 年 11 月） |
| Sanctuary Phoenix（第 7 代） | 170 cm | 70 kg | NDA（每只手 20–21） | 25 kg | NDA | 约 \$65k（估计） | 零售 / 制造试点 |
| 傅利叶 GR-2 | 175 cm | 65 kg | 53（每只手 12） | 每臂 3 kg | NDA | 约 \$150k+ | 研究 / 企业 |
| 1X NEO | 约 168 cm | 约 30 kg | 75（每只手 22） | 约 25 kg 搬运 | 1.4 m/s | \$20k / \$499 每月 | 预订 10,000+ 台；2026 年 4 月起在 Hayward 生产；截至 2026 年 12 月 28 日未宣布任何交付 |

**Figure 02** [FigureAI2024] 运行 **Helix** VLA（7–9 Hz 的系统 2 VLM + 200 Hz 的系统 1 运动策略，上半身 35 自由度），并在为期 10 个月的 Spartanburg 试点中协助生产了 30,000 余辆 BMW X3——这是迄今被引用最多的真实世界人形机器人部署。**Tesla Optimus Gen 2**（57 kg，明显轻于第一代的约 73 kg，11 个指尖触觉传感器，定制执行器）在内部用于电芯分拣；Tesla 的目标是规模化后约 \$20–30k，但尚未确定面向消费者的价格。**宇树 G1**（基础版 \$13.5k）是最容易获得的研究用人形机器人，也是事实上的学术标准，2025 年出货 5,500 余台；**H1** 曾以 3.3 m/s 保持全尺寸电动人形机器人的速度纪录，该纪录早已被超越：2026 年 8 月，宇树展示了一款冲刺原型机，声称速度达 12.66 m/s。**Agility Digit** 是首个从事全职商业工作的人形机器人（在 GXO 仓库搬运 100,000 余个周转箱），但有意设计为低灵巧度——专为物流而非操作打造。**1X NEO** 格外轻巧（约 30 kg），采用专利**腱驱动**（tendon-drive）执行器（约 22 dB，头部损伤标准 < 250）以保证家用安全，并搭载 **Jetson Thor**。

> ⚠️ Atlas、Figure 03、H2、R1、G1 和 NEO 各行依据厂商官网（2026 年 12 月 29 日查询）。其他平台的重量、自由度和价格部分来自媒体报道或估计。

### 新平台与状态变化（2025 年 10 月 – 2026 年 12 月）

**Figure 03** [Figure2025F03]（2025 年 10 月 9 日发布）是首款明确围绕 VLA 协同设计的旗舰人形机器人。Figure 表示，与 Figure 02 相比，新相机系统每个相机的帧率约提高一倍、延迟降至约四分之一、视场角宽约 60%；每只手新增一个掌心相机，指尖触觉传感器可分辨几克量级的力——这些感知输入直接服务于 Helix 的系统 1。其他改动面向家庭场景：柔软、可清洗的织物外壳，质量比 F.02 低约 9%，以及通过脚部线圈实现的 **2 kW 无线感应充电**，使机器人能自主停靠充电。Figure 的 **BotQ** 工厂初期设计产能约为每年 12,000 台人形机器人，并提出四年内生产 100,000 台的目标。2026 年 4 月，公司报告已交付 350 多台、产速达到每小时一台，7 月造出第 1,000 台；其中大部分用于自身研究、数据采集和试点。2026 年 6 月，Figure 03 重返 BMW Spartanburg 从事零件*排序*，这比此前的钣金上料更难。Figure 于 2025 年 11 月报告，其 Figure 02 机队在 BMW Spartanburg 部署结束后已退役；部署期间，这些机器人参与生产班次，上料超过 90,000 个钣金件，并为 30,000 余辆 X3 的生产作出贡献（公司自报）。

**Figure 03 上的 Helix 02** [Figure2026]（2026 年 1 月下旬）是 Figure 首个用到 Figure 03 全身的软件版本。它是一个统一感知、平衡、运动与操作的单一学习型系统，分为三层：System 2 负责语义推理，System 1 以高频将感知转化为全身运动，新增的 **System 0** 以约 1 kHz 运行，负责平衡与协调。约 1 kHz 的回路是一项与硬件相关的变化：平衡如今作为学习型控制器以这一频率运行，而该频率以往只属于经典的关节级控制。Figure 的旗舰演示是约 4 分钟的自主洗碗机卸载与装载。2026 年 5 月，一组轮换的机器人还在 200 小时的公开直播中分拣了 249,560 件包裹，约每件 2.9 秒；Figure 报告没有硬件故障，但未公布错误率。其后继者 **Helix 2.5**（2026 年 9 月）在 30 个未见家庭中接受了测试（见[机器人数据与遥操作](./09_robot_data_and_teleoperation.md)）。

**人形机器人上的 Gemini Robotics 2。** Google DeepMind 的 Gemini Robotics 2（2026 年 7 月 30 日）从以上半身为主的控制转向**全身人形控制**：它可以在推理的同时行走、下蹲和操作，并在 Apptronik 的 Apollo 2 上进行了演示。配套的 **Gemini Robotics On-Device 2** 在机器人本地运行，仅需数小时数据即可适配新的具身形态。这两个模型仅向早期访问合作伙伴开放，而 ER 2 规划器可在 Google AI Studio 中使用 [GeminiRobotics2026]。借助 **Gemini Robotics 2.5**（2026 年 11 月 10 日），配备 22 自由度 Sharpa 灵巧手的 Apollo 2 在 Mercedes-Benz 位于 Kecskemét 和 Sindelfingen 的在产线上分拣金属支架。Google 报告成功率为 96%，但未给出试验次数或节拍时间。

**Boston Dynamics Atlas（产品版）。** 在 CES 2026（2026 年 1 月）上，现代汽车与 Boston Dynamics 展示了面向量产的电动 Atlas：现代汽车表示计划自 2028 年起将其部署在佐治亚州 Metaplant 工厂，并在美国建设机器人制造产能；Boston Dynamics 则确认与 Google DeepMind 合作，将 Gemini Robotics 模型引入 Atlas。Boston Dynamics 现已列出：56 个自由度、190 cm、90 kg、2.3 m 工作半径、可由机器人自行更换的 4 小时电池，以及 IP67 防护。新款机械手（2026 年 10 月）有四根手指、13 个自由度；为降低成本和故障点，有意省去了第五指。在 2026 年 12 月公布的 Metaplant 一周测试中，Atlas 完成了完整的零件排序订单，98% 的零件放置正确，**约每 20 分钟一次干预**。公司表示其速度仍只有真实产线所需的一半左右，预计 2027 年可投入生产；现代汽车的路线图则从 2028 年开始零件排序工作。另外，Boston Dynamics 与 TRI 展示了用单个语言条件的**大型行为模型**驱动 Atlas 全身完成长时程任务（2025 年 8 月；见[通用 vs. 专用](./11_generalist_vs_specialist.md)）。

**1X NEO** 于 2025 年 10 月 28 日开放消费者预订，售价 \$20,000（或 \$499/月订阅），计划 2026 年在美国交付。1X 明确表示 NEO 在上市时并非完全自主：**“专家模式”（Expert Mode）**允许 1X 的操作员（在用户同意下）对机器人进行遥操作，以完成其 Redwood AI 模型尚无法完成的任务，这既用于提供服务，也用于采集训练数据——相当于自动驾驶中安全员模式在家用机器人上的对应物。2026 年 4 月，位于加州 **Hayward** 的工厂开始全面生产，宣称年产能最高 10,000 台；7 月，1X 展示了每只 25 自由度（手部 22、腕部 3）的腱驱动灵巧手。公司承诺在 2026 年底前完成首批交付；截至 12 月 28 日尚未宣布任何交付。

**Tesla Optimus。** Tesla 在 2025 年展示了 Optimus “V2.5”，但未能实现其 2025 年初提出的在内部部署数千台的设想。2025 年 11 月，股东批准了一项以交付一百万台 Optimus 为里程碑之一的 CEO 薪酬方案；在 2025 年第四季度财报电话会（2026 年 1 月）上，Tesla 表示将停产 Model S/X，并将 Fremont 的产能改造为 Optimus 产线，长期目标约为每年 100 万台，第三代 Optimus 随后推出。在 2026 年第三季度财报电话会（10 月 21 日）上，Musk 称设计年产能 100 万台的 Fremont 产线已开始“早期生产”。12 月 3 日，他把规模化的有用产出时间定在 2027 年第四季度前后。V3 至今仍未公开发布，也没有外部客户拿到机器人；The Information 报道称，目前的机器人主要用于内部测试和数据采集。

**宇树**在产品线两端同时扩展：**R1**（2025 年 7 月；现价 \$5,900，20 关节的 R1 AIR 为 \$4,900）是市场上最便宜的完整人形机器人；**H2**（2025 年 10 月，31 自由度，\$29,900）则是 H1 的全尺寸继任者。宇树的开源软件栈（支持 Go2/B2/H1/G1/H2/R1/A2 的 SDK2、XR 遥操作、LeRobot 集成）及其开放的 **UnifoLM** VLA/世界模型发布，使其成为学术界人形机器人学习的参考平台。

**优必选 Walker S2**（2025）引入了**自主热插拔换电**，让机器人能够自行更换电池以接近连续运行——这是对“开放问题”中所列续航限制的工程化回应。更轻的 **Walker S3**（59.3 kg，2026 年 11 月）换电只需 30 秒。优必选称，截至 2026 年 12 月 26 日已累计生产 5,000 台工业人形机器人（含轮式型号），但未说明有多少在客户现场工作。

**Agility Digit 5**（2026 年 9 月 15 日发布）将负载提高到 22.7 kg，设计目标是无需围栏即可在人附近工作。它仍是原型机：计划 2027 年上半年开放早期访问。

---

## 产业现状、融资与资本市场（2025–2026）

2025–26 年流入具身智能的资本超过了以往任何一轮机器人周期。下表列出经公司公告或主要财经媒体证实的事件；凡注明估值者均为投后估值。

| 日期 | 公司 | 事件 | 意义 |
|------|---------|-------|--------------|
| 2025 年 2–3 月 | Apptronik | \$403M A 轮（含 Google） | Apollo 也被用作 Gemini Robotics 的具身之一 |
| 2025 年 7 月 | 智元（AgiBot） | 取得科创板上市公司上纬新材（Swancor Advanced Materials）控股权 | 进入中国公开市场的间接路径 |
| 2025 年 8 月 | NVIDIA | Jetson Thor 全面上市（开发套件 \$3,499） | 人形 VLA 的标准机载计算平台 |
| 2025 年 9 月 | Figure AI | 超过 \$1B 的 C 轮，投后估值 \$39B；与 Brookfield 合作 | 估值最高的人形机器人初创公司；为 BotQ 和 Go-Big 数据提供资金 |
| 2025 年 10 月 | 1X | NEO 开放消费者预订（\$20k / \$499 每月） | 美国首个面向大众市场的家用人形机器人产品 |
| 2025 年 11 月 | Physical Intelligence | \$600M B 轮融资，估值 \$5.6B | 规模最大的“机器人大脑”（仅做模型）公司 |
| 2026 年 1 月 | 现代汽车 / Boston Dynamics | CES 上发布产品版 Atlas；自 2028 年起部署于 Metaplant | 汽车主机厂承诺以生产规模采用人形机器人 |
| 2026 年 1 月 | Tesla | Fremont 产能将改用于 Optimus | 整车产线向人形机器人产线转换 |
| 2026 年 1 月 | Skild AI | \$1.4B C 轮，估值超过 \$14B，由 SoftBank 领投 | 跨具身“Skild Brain”；2026 年稍后宣称年度经常性收入达 \$100M |
| 2026 年 1 月 | Figure AI | 为 Figure 03 发布 Helix 02 | 用于全身控制的单一学习型 System 0/1/2 技术栈 |
| 2026 年 2 月 | Apptronik | \$520M 追加融资；A 轮合计超过 \$935M | 新投资方包括 John Deere、AT&T Ventures 和 QIA |
| 2026 年 7 月 | Google DeepMind | Gemini Robotics 2 / ER 2 / On-Device 2 | 全身人形 VLA；VLA 与 On-Device 仅向早期访问合作伙伴开放 |
| 2026 年 7 月 | 美国 FCC | 把外国制造的“先进机器人设备”列入受管制清单（Covered List） | 新的外国人形机器人型号如无豁免便无法获得在美销售授权；已有型号可继续销售 |
| 2026 年 7 月 | Humanoid（英国） | \$152M A 轮，估值 \$1.35B | 欧洲首家纯人形机器人独角兽 |
| 2026 年 8 月 | 宇树 | 在上海科创板上市；以每股 ¥150.80 募资约 ¥6.1B | 首日开盘 +629%，收盘 +460%（市值约 ¥342B） |
| 2026 年 11 月 | Agility | 通过 SPAC 在纳斯达克上市（AGLT）；募资总额约 \$465M | 首家在美国上市的纯人形机器人厂商 |
| 2026 年 12 月 | Physical Intelligence | 以 \$20.6B 估值融资约 \$1.5B（Forbes 和 Reuters 援引知情人士） | 估值为 2025 年 11 月的 3.7 倍；与 π1 同日 |
| 2026 年 12 月 | 中国商务部 | 对部分足式机器人、关节、软件和技术实行出口许可（12 月 29 日起） | 多数双足机器人似乎不受限；软件和技术规则则将其涵盖 |

四种结构性模式尤为突出。**(1) 大脑 vs. 本体：** 仅做模型的公司（Physical Intelligence、Skild AI、Generalist AI、Google DeepMind 的 Gemini Robotics）如今的融资规模已与硬件厂商相当，估值高于其中多数（390 亿美元的 Figure 仍居首位），押注价值将由策略而非本体获取。据报道，Physical Intelligence 的估值在 2025 年 11 月至 2026 年 12 月间增至近四倍。**(2) 垂直整合：** Figure、Tesla 和 1X 同时自研本体和模型，认为数据飞轮需要拥有已部署的机队。**(3) 中国的数量优势：** 宇树、优必选、智元、银河通用（Galbot）、傅利叶等以最低的价格交付最大的出货量，背后有地方政府补贴、国家支持的数据采集中心，以及世界人形机器人运动会（北京，2025 年 8 月）等公开活动的支撑；它们通往公开市场的路径（宇树在上海、优必选在香港、智元通过上市公司）使其能够获得美国同行大多需通过私募获取的资本。Counterpoint Research 统计，2026 年前九个月全球出货超过 38,000 台人形机器人；第三季度智元（28.8%）、宇树（26.1%）和优必选（19.8%）合计占据四分之三的市场，其中包含轮式型号。**(4) 分裂的市场：** FCC 规则允许已获授权的机器人继续在美国销售，但阻断新型号，这直接影响以宇树硬件为标准平台的研究实验室。2026 年 6 月，美国国防部还把宇树列入与中国军方有关联的企业名单。

> ⚠️ 该领域的部署数据绝大多数为公司自报。截至 2026 年 12 月，尚无人形机器人厂商公布过经审计的、在付费、自主、全班次运行中超出试点规模的机器人数量。上市带来了经审计的*财务数据*，而这些数据令人清醒：Agility 的申报文件显示，2025 年销售额为 \$1.78M，净亏损 \$138M（据 Humanoids Daily 报道）；宇树虽然盈利（2026 年第三季度营收 ¥665M、净利润 ¥113M），但其 2025 年前三季度人形机器人相关收入约 74% 来自科研与教育。

---

## 机械臂与灵巧手

| 平台 | 自由度 | 负载 | 工作半径 | 重复定位精度 | 力矩传感 | 价格 |
|----------|-----|---------|-------|---------------|----------------|-------|
| Franka Research 3 (FR3) | 7 | 3 kg | 855 mm | ±0.1 mm | 全部 7 个关节 | 约 \$25–30k |
| Universal Robots UR5e | 6 | 5 kg | 850 mm | ±0.03 mm | 可选腕部力/力矩传感器 | 约 \$35k |
| Trossen WidowX 250 S | 6 | 250 g | 650 mm | — | 无 | 约 \$3.1k |
| UFACTORY xArm 7 | 7 | 3.5 kg | 700 mm | ±0.02 mm | 无 | 约 \$12k |
| Shadow Dexterous Hand | 24（20 个主动驱动） | 5 kg 抓握 | — | — | 100+ 个传感器 | 询价 |
| Allegro Hand v4 | 16 | 约 1.5 kg | — | — | 逐关节力矩 | 约 \$15k |

**Franka Research 3**（Panda 的继任者）之所以成为主流的操作研究机械臂，正是因为它具备**逐关节力矩传感器**和 1 kHz 控制回路，可为接触丰富的任务估计外力。**WidowX 250 S**（\$3.1k，250 g 负载）是低成本模仿学习研究的主力，也是 BridgeData V2 及许多 ACT/扩散策略论文所用的机械臂。在灵巧性方面，**Shadow Dexterous Hand**（24 自由度，腱驱动，100+ 个传感器，采样率最高 1 kHz；其与 Google DeepMind 联合开发的三指 **DEX-EE** 变体增加了基于立体相机的触觉指尖）和 **Allegro Hand**（16 自由度，电流控制的无刷直流电机）是研究领域的标准。

---

## 计算与传感器

```mermaid
graph LR
    S["传感器"] --> C["边缘计算"]
    S1["RealSense D455<br/>RGB-D 95mm 基线"] --> S
    S2["GelSight / DIGIT 360<br/>视觉触觉"] --> S
    S3["本体感知 / IMU"] --> S
    C -->|"Jetson AGX Orin 275 TOPS"| A["VLA 推理"]
    C -->|"Jetson Thor 128GB Blackwell"| A
    A --> M["电机驱动<br/>QDD / 腱驱动"]
    style C fill:#2d6a4f,color:#fff
    style A fill:#1d3557,color:#fff
```

**计算。** **Jetson AGX Orin**（最高 275 INT8 TOPS，64 GB）是 2022–2025 年的参考机器人 SoC（用于 Apptronik Apollo）。其继任者 **Jetson Thor**（Blackwell GPU，14 核 Neoverse-V3AE，128 GB，约 2,070 FP4 TFLOPS，40–130 W；2025 年 8 月全面上市）宣称相对 Orin 实现 **7.5 倍性能和 3.5 倍能效**，是 1X NEO 和 NVIDIA GR00T 参考人形机器人的机载大脑。需要注意，**GR00T 是软件/AI 平台**，而非芯片：GR00T N1 双系统 VLA *运行于* Thor 之上，而*训练于* H100/B100 集群（见 [VLA 模型](./01_vla_models.md)）。自 Thor 于 2025 年 8 月全面上市（开发套件 \$3,499）以来，**端侧 VLA** 已从例外变为常态：Google DeepMind 发布了 **Gemini Robotics On-Device**（2025 年 6 月），这是一个经过优化、可在机器人本地运行的 VLA，面向对延迟和网络连接敏感的场景，随后又推出了 **On-Device 2**（2026 年 7 月，面向早期访问合作伙伴），仅需数小时数据即可适配新具身；NVIDIA 的 **GR00T N1.7**（3B）提供 ONNX/TensorRT 导出和服务端-客户端策略 API，便于在 Jetson 级硬件上部署。同时生成视频的世界动作模型如今也能装上机器人：**GR00T 2 Lightning**（2026 年 11 月）在宇树 G1 的 Jetson Thor 上每次预测耗时 124 ms，足以在 50 Hz 全身控制器之上约每秒重新规划一次。Figure 的 Helix 同样将其两个系统都运行在嵌入式 GPU 上，不依赖云端。

**传感器。** **Intel RealSense** D435/D455 仍是无处不在的 RGB-D 相机（D455 的 95 mm 基线和全局快门 RGB 在远距离下深度效果更好），如今由 RealSense 公司生产，该公司于 2025 年 7 月从 Intel 分拆，并于 2026 年 9 月被 Cognex 收购。**视觉触觉传感器**——**GelSight**（25–50 µm/像素的表面几何）和 **DIGIT**（320×240 @ 60 fps，由 Meta 开源）——将触觉转换为可与 RGB-D 融合的类图像信号；2024 年的 **Digit 360**（GelSight + Meta）将其推进到约 830 万个触觉单元（taxel），具备全向、多模态传感能力。它们在灵巧操作中的作用详见[机器人感知](./08_perception_for_robotics.md)。

**执行器。** **准直驱（QDD）**——即配以低减速比（≤10:1）行星减速器的无刷直流电机——提供可反向驱动性、高控制带宽（电流即力矩，无需力矩传感器）和抗冲击性，代价是峰值力矩低于谐波减速器方案。该方案由 MIT Cheetah 开创，如今已成为宇树四足/人形机器人的标准；1X NEO 的腱驱动是一种相关的柔顺变体。典型力矩密度为 7–20 N·m/kg（摆线 QDD 最高约 64 N·m/kg）。

---

## 关键论文 / 技术参考

| 参考文献 | 作者/机构 | 年份 | 会议/类型 | 主要贡献 |
|-----------|-----------|------|------------|-----------------|
| Learning Fine-Grained Bimanual Manipulation (ALOHA) | Zhao, Kumar, Levine, Finn | 2023 | RSS | 低成本双臂硬件范式 |
| DIGIT: low-cost compact tactile sensor | Lambeta et al. (Meta) | 2020 | RA-L / arXiv:2005.14679 | 开源的基于视觉的指尖触觉传感器 |
| MIT Cheetah 3 (QDD legged design) | Bledt et al. (MIT) | 2018 | IROS | 面向足式机器人的本体感知 QDD 驱动 |
| GR00T N1 | NVIDIA | 2025 | arXiv:2503.14734 | 双系统 VLA；L40 上每 16 个动作块 63.9 ms |
| Jetson Thor platform | NVIDIA | 2025 | 产品（2025 年 8 月全面上市） | 面向人形机器人的 128 GB Blackwell 边缘计算 |
| Open-TeleVision | Cheng, Li, Yang, Yang, Wang | 2024 | CoRL | 基于 Apple Vision Pro 的沉浸式人形机器人遥操作 |
| Introducing Figure 03 | Figure AI | 2025 | 产品发布（2025 年 10 月） | 为 VLA 协同设计的人形机器人：新相机、掌心相机、触觉指尖、感应充电 |
| DexUMI | Xu, Zhang, Hou, Xu, Fan, Veloso, Song | 2025 | CoRL | 与目标机器人手协同设计、用于数据采集的外骨骼硬件 |
| Gemini Robotics On-Device | Google DeepMind | 2025 | 模型发布（2025 年 6 月） | 在机器人硬件本地运行的 VLA |
| GR00T N1.7 | NVIDIA | 2026 | 开放模型（代码 Apache 2.0；权重 NVIDIA Open Model License） | 支持 TensorRT 导出和全身控制器的 3B 人形 VLA |
| Introducing Helix 02 | Figure AI | 2026 | 公司博客（2026 年 1 月） | Figure 03 上的 System 0/1/2 全身控制；约 1 kHz 的学习型平衡层 |
| Gemini Robotics 2 / On-Device 2 | Google DeepMind | 2026 | 模型发布（2026 年 7 月） | 全身人形 VLA；端侧仅需数小时数据即可适配新具身 |
| GR00T 2 Lightning | NVIDIA | 2026 | 白皮书（2026 年 11 月） | 在 G1 机载运行的 2B 世界动作模型；Jetson Thor 上 124 ms |
| Actions and Agents for Long-Horizon Work | Boston Dynamics | 2026 | 公司博客（2026 年 12 月） | Atlas 在现代汽车工厂的三层技术栈，并给出干预率 |

---

## 基准 / 规格对比

| 平台 | 指标 | 数值 | 可信度 |
|----------|--------|-------|-----------|
| 宇树 H1 | 最高速度 | 3.3 m/s（当时的纪录） | 高（官方） |
| Jetson Thor vs Orin | 性能 / 能效 | 7.5× / 3.5× | 高（NVIDIA） |
| Franka FR3 | 重复定位精度 / 控制频率 | ±0.1 mm / 1 kHz | 高（官方） |
| Shadow Hand | 自由度 / 传感器采样率 | 24 / 最高 1 kHz | 高（2024 年 12 月数据手册） |
| Digit 360 触觉 | 触觉单元数 | 约 830 万 | 高（GelSight/Meta） |
| Agility Digit（Digit 4 一代） | 商业吞吐量 | 100,000+ 周转箱（GXO） | 高（已报道） |
| Figure 03 vs Figure 02 | 相机帧率 / 延迟 / 视场角 | 约 2× / 约 ¼ / 约 +60% | 中（公司自报） |
| Figure 03 | 无线充电功率 | 2 kW（感应式，经由脚部） | 中（公司自报） |
| Figure BotQ | 初期年产能 / 峰值产速 | 约 12,000 台人形机器人 / 每小时 1 台（2026 年 4 月） | 中（公司自报） |
| Figure 02 @ BMW | 上料零件数 / 支持生产的 X3 数量 | 90,000+ / 30,000+ | 中（公司自报） |
| 宇树 R1 / H2 | 不含税和运费的标价 | \$4,900 起 / \$29,900 | 高（官方，2026 年 12 月） |
| 1X NEO | 价格 | \$20,000 或 \$499/月 | 高（官方） |
| Boston Dynamics 产品版 Atlas | 自由度 / 举重能力 | 56 / 峰值 50 kg，持续 30 kg | 高（官方） |
| 现代汽车 Metaplant 的 Atlas | 零件放置正确率 / 干预 | 98% / 约每 20 分钟一次 | 中（公司自报） |
| Helix 02 System 0（Figure 03） | 控制频率 | 约 1 kHz | 中（公司自报） |
| Figure 03 上的 Helix 02 | 包裹分拣，200 小时直播 | 249,560 件包裹（约每件 2.9 秒） | 中（公开视频；无错误率） |

---

## 优缺点

| 方面 | 优点 | 缺点 |
|--------|------|------|
| 电动 QDD 驱动 | 可反向驱动、抗冲击、透明的力控制 | 峰值力矩低于谐波减速器方案 |
| 灵巧多指手 | 实现精细操作（折叠、铰接物体操作） | 昂贵、易损、高自由度控制负担 |
| 边缘计算（Jetson Thor） | 机器人端运行数十亿参数 VLA 推理 | 移动平台上 40–130 W 的功耗/散热预算 |
| 研究用人形机器人（宇树） | 价格可承受、数据手册完整、可复现 | 负载/灵巧性低于旗舰平台 |
| 旗舰人形机器人（Figure/Atlas） | 能力强、有真实试点；主要规格现已公开 | 无公开价格、供货有限、可靠性数据稀少 |
| 消费级家用人形机器人（1X NEO、Figure 03） | 质量轻、外壳柔软、订阅定价；家庭数据飞轮 | 依赖遥操作辅助的自主性；隐私；可靠性未经证实 |
| 低价中国人形机器人（宇树 R1/G1） | 入门价低于 \$15k（R1 约 \$6k）；开放 SDK；出货量大 | 负载小、灵巧性有限；新型号无法获得美国授权；存在安全方面的担忧 |

---

## 开放问题与研究空白

- **执行器能量密度与续航。** 大多数人形机器人每次充电只能工作 1.5–5 小时；限制部署时长的往往是能量密度，而非智能。
- **可负担的灵巧性。** 高自由度机械手（Shadow、Allegro）价格仍在 \$15k 以上且易损；廉价而鲁棒的灵巧手是家用机器人的关键门槛技术。
- **触觉标准化。** 视觉触觉传感器缺乏通用的数据格式和大规模数据集，阻碍了触觉基础模型的发展（见[未来趋势](../12_research_frontier_2024_2026/07_future_trends.md)）。
- **规格透明度。** 主要规格如今更容易查到，但围绕价格、执行器、工作周期和故障率的 NDA 文化，仍阻碍着可复现的基准测试和公平的跨平台比较。
- **机载 VLA 的散热/功耗。** 在移动平台的散热约束下于 Jetson Thor 上运行大型双系统模型，迫使人们在精度与延迟之间作出权衡，而这种权衡尚未得到充分刻画。
- **新硬件的仿真到现实迁移。** 每种新具身都需要重新调整策略；与硬件无关的控制（参见 UMI，见[机器人数据与遥操作](./09_robot_data_and_teleoperation.md)）仍不成熟。
- **安全认证。** 目前尚无公认标准能针对特定硬件平台认证学习式策略在人员附近运行的安全性。针对动态稳定（足式/人形）工业机器人的 ISO 标准 **ISO 25785-1** 在 2026 年仍是委员会草案（意见征集期于 7 月结束）。中国于 2026 年 2 月发布了首个人形机器人国家标准体系。
- **供应链风险。** 人形机器人执行器依赖稀土永磁体；Tesla 曾指出中国 2025 年 4 月对稀土磁体的出口限制影响了 Optimus 的生产，凸显了大多数非中国厂商对单一国家的依赖。2026 年的 FCC 规则和中国出口规则又对整机、软件和技术诀窍增加了限制。
- **遥操作辅助的自主性。** 以远程操作员兜底方式上市的家用机器人（1X NEO 的“专家模式”）引发了隐私、劳动和责任方面的问题，也使“自主”说法难以审计。
- **从试点到机队。** 已宣布的工厂产能（BotQ 每年约 1.2 万台、Tesla 每年 100 万台的目标、现代汽车的计划）远超已证实的部署规模；没有任何厂商公开报告机队规模下的可靠性（平均故障/干预间隔时间）。Boston Dynamics 在一周试点中给出的约每 20 分钟一次干预，是迄今最坦率的数字，也说明该领域距离无人值守班次还有多远。

---

## 延伸阅读

- [NVIDIA Jetson Thor 发布公告（2025 年 8 月）](https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/) — 面向人形机器人的边缘计算
- [Figure Helix / BMW 部署](https://www.figure.ai/news/helix) — 生产环境中的系统 1/2 人形机器人控制
- [DIGIT 触觉传感器 (arXiv:2005.14679)](https://arxiv.org/abs/2005.14679) — 开源的基于视觉的触觉
- [Shadow Dexterous Hand 技术规格（2024 年 12 月）](https://shadowrobot.com/) — 24 自由度腱驱动机械手
- [宇树 G1 / H1 官方规格](https://www.unitree.com/g1/) — 易于获取的研究用人形机器人
- [GR00T N1 (arXiv:2503.14734)](https://arxiv.org/abs/2503.14734) — 运行于人形机器人硬件的双系统 VLA
- [Introducing Figure 03](https://www.figure.ai/news/introducing-figure-03) — 为 Helix 和家庭场景设计的第三代人形机器人
- [1X NEO](https://www.1x.tech/neo) — 消费级家用人形机器人（2025 年 10 月开放预订）
- [Boston Dynamics Atlas](https://bostondynamics.com/atlas/) — 电动 Atlas 与现代汽车部署
- [宇树开源 SDK 与遥操作](https://github.com/unitreerobotics) — xr_teleoperate、unitree_lerobot、UnifoLM
- [Isaac GR00T (GitHub)](https://github.com/NVIDIA/Isaac-GR00T) — 支持 TensorRT 部署和 GEAR-SONIC 全身控制的 N1.7
- [Figure Helix 02](https://figure.ai/news/helix-02) — Figure 03 上的 System 0/1/2 全身控制
- [Gemini Robotics 2（DeepMind 博客）](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/) — 全身人形 VLA 与 On-Device 2
- [Gemini Robotics 2.5（DeepMind 博客）](https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/) — Apollo 2 在 Mercedes-Benz
- [Boston Dynamics：Atlas 在现代汽车 Metaplant](https://bostondynamics.com/blog/actions-and-agents-for-long-horizon-work/) — 三层技术栈、成功率与干预率
- [Figure：Ramping Figure 03 Production](https://www.figure.ai/news/ramping-figure-03-production) 与 [F.03 at BMW](https://www.figure.ai/news/f-03-at-bmw) — 制造速度与工厂作业
- [1X：NEO's Hands](https://www.1x.tech/discover/neos-hands) 与 [NEO Factory](https://www.1x.tech/discover/neo-factory) — 25 自由度腱驱动灵巧手、Hayward 生产
- [FCC 情况说明，2026 年 7 月 28 日（PDF）](https://docs.fcc.gov/public/attachments/DOC-423682A1.pdf) — 针对外国制造先进机器人设备的规则
- [宇树上海上市首日（SCMP）](https://scmp.com/tech/tech-trends/article/3364499/unitree-robotics-surges-629-us66-billion-valuation-shanghai-share-debut) — 发行价与首日交易
