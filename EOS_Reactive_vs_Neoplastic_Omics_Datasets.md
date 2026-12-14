# 反应性嗜酸性粒细胞增多（HE_R）vs 肿瘤性/克隆性嗜酸性粒细胞增多（HE_N）组学数据集检索报告

> **检索日期**：2026-12-08  
> **检索数据库**：NCBI GEO (`gds`)、NCBI BioProject / SRA、NCBI dbGaP、EMBL-EBI ArrayExpress / BioStudies、OmicsDI、PRIDE / jPOST / iProX (ProteomeXchange)、MetaboLights、CNCB/NGDC GSA 及 PubMed/PMC 文献溯源。  
> **质控说明**：本目录中所有编号（Accession）均已通过对应数据库官方 API 或原始记录核验；已剔除文献/检索摘要中错配或无关的编号（如 `GSE69653`、`GSE128169`、`GSE45002`、`PXD052188` 等）。

---

## 核心检索结论（研究设计关键洞察）

1. **单一公共队列内“头对头直接比较”纯化反应性 vs 肿瘤性嗜酸性粒细胞的组学数据极其稀缺**：
   - 领域内最具代表性的直接对照研究 **Andersen et al., *Oncotarget* 2015**（对纯化嗜酸性粒细胞开展 WES + Illumina 450K DNA 甲基化，直接比较反应性 vs 克隆性/疑似克隆性 vs I-HES，并提出 285 CpGs / 128 基因表观特征）**未将原始数据上传至 GEO/EGA**，仅提供论文附表。
   - 造成公共数据稀缺的两大客观原因：① **临床罕见性**（CEL-NOS、MLN-TK 如 `PDGFRA/PDGFRB/FGFR1/JAK2` 重排患者稀少，且临床测序多为受控访问的靶向 NGS/WGS）；② **技术瓶颈**（成熟嗜酸性粒细胞富含内源性 RNase、转录本丰度低且易裂解，常规 Ficoll 分离及传统 10x 3' 建库极易丢失）。
2. **近年来（2024–2026）单细胞与多组学已出现重要突破**：
   - **HES / CEL 骨髓与外周血单细胞**：2026 年浙江大学应颂敏团队在 *J Hematol Oncol* 发布的 **`PRJCA055127`**（GSA）覆盖了 HES/CEL 患者骨髓与外周血嗜酸性粒细胞成熟/未成熟谱系单细胞数据；2025 年 *JCI* 发布的 **`PRJNA1259076`/`PRJNA1259077`**（dbGaP）提供了 L-HES 与 I-HES 的多模态单细胞（scRNA-seq + CITE-seq + TCR-seq）。
   - **纯化人嗜酸性粒细胞单细胞（反应性/哮喘/EoE）**：采用 **BD Rhapsody + RNase 抑制剂**（`E-MTAB-14010`）、**重力微孔 Seq-Well / Hive CLX**（`GSE256088`）、**10x Genomics Flex 固定单细胞**（`GSE299751`）及优化方案（`GSE276583`）已成功获得高质量人嗜酸性粒细胞单细胞图谱。
   - **骨髓嗜酸性粒细胞 4 阶段分化参考**：`GSE229822` / `E-MTAB-12894` 提供了健康人骨髓嗜酸性粒细胞 Stage I–IV 分选 RNA-seq，可作为判断肿瘤性成熟阻滞/异常分化的核心基线。
   - **配对转录组 + 蛋白质组**：日本研究团队（`PRJDB18153`–`PRJDB18183` 与 `PXD052200`–`PXD065418`）构建了纯化人嗜酸性粒细胞在 ABPA、哮喘及多种细胞因子刺激下的标准化配对 RNA-seq + 蛋白质组库。

---

## 一、核心直接相关数据集：HES / 克隆性（HE_N）vs 反应性/未明原因（HE_R / HE_US / L-HES）

### 1.1 单细胞与多模态组学（HES / CEL / L-HES）

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 对应疾病/分组 | 物种 | 发表年份 / PMID / 备注 | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`PRJCA055127`** | CNCB GSA | scRNA-seq | HES/CEL 患者骨髓（BM）及外周血（PB）单细胞转录组，区分未成熟与成熟嗜酸性粒细胞亚群（健康骨髓对照使用 `GSE120221`） | **HES / CEL（肿瘤性/高嗜酸骨髓谱系）** | 人类 | 2026 / *J Hematol Oncol* 19:18 (DOI: `10.1186/s13045-026-01782-x`, Wu et al.) | GSA 申请/公开 |
| **`PRJNA1259076`** / **`PRJNA1259077`** | NCBI BioProject / dbGaP | scRNA-seq + CITE-seq (ADT) + TCR-seq + 5000× 靶向扩增子 | 2 例 L-HES（其中 1 例含 JAKi 治疗前后配对）+ 1 例特发性 HES（I-HES）对照 PBMC 多模态单细胞测序 | **L-HES（淋巴细胞变异型反应性）vs I-HES** | 人类 | 2025 / *JCI* (DOI: `10.1172/JCI190853`, `PMC12578380`, Choi et al.) | dbGaP 受控访问 |

### 1.2 基因组学与融合/克隆性鉴定（MLN-TK / CEL-NOS / I-HES）

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 对应疾病/分组 | 物种 | 发表年份 / PMID / 备注 | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`phs003180.v1.p1`** (`PRJNA924500`/`PRJNA924501`) | dbGaP | WGS（肿瘤-正常配对） | 11 例 *PDGFR* 重排 HES/MLN-TK 患者肿瘤与配对正常组织全基因组测序 | **肿瘤性：PDGFR 重排 HES / MLN-TK** | 人类 | 2023 / *Blood Advances* (Rheinbay & Klion et al.) | dbGaP 受控访问 |
| **`PRJNA398726`** | NCBI SRA / BioProject | Targeted Exome Sequencing | **30 个 SRA 实验**；检测特发性嗜酸性粒细胞增多患者中潜在克隆性体细胞突变 | **I-HES 克隆性 vs 非克隆性鉴别** | 人类 | 2017 / *Idiopathic Hypereosinophilia Is Clonal Disorder?* | SRA 公开 |
| **`GSE182820`** (`GSE182817` + `GSE182785`) | NCBI GEO / SRA | 靶向 30 基因髓系 NGS（n=22）+ 400K SNP Array（n=9） | 5q32/`PDGFRB` 重排髓系肿瘤：13 例初诊 + 8 例缓解期配对 NGS，9 例 CNV/SNP 芯片 | **肿瘤性：MLN-PDGFRB** | 人类 | 2021 / PMID `34859285` | GEO/SRA 公开 |
| **`GSE185446`** (`PRJNA769106`) | NCBI GEO / SRA | Oxford Nanopore 长读长测序 | n=12；针对 `PDGFRA`、`PDGFRB`、`FGFR1`、`PCM1::JAK2` 融合基因的靶向纳米孔筛查 | **肿瘤性：MLN-TK（四大经典融合）** | 人类 | 2022 / PMID `34772467` | GEO/SRA 公开 |
| **`PRJNA966196`** | NCBI SRA / BioProject | 靶向基因 Panel 测序 | **40 个 SRA 实验**；骨髓、外周血及**分选成熟嗜酸性粒细胞/白细胞**测序，判定伴发高嗜酸为克隆源性还是反应性 | **肿瘤伴发高嗜酸：克隆性 vs 反应性溯源**（FLT3-ITD AML） | 人类 | 2023 / `PMC10393187` | SRA 公开 |
| **`PRJNA812744`** | NCBI SRA | 高通量测序（融合鉴定） | 伴 t(5;12)(q31;p13) `IL3::ETV6` 新型融合基因的 CEL-NOS | **肿瘤性：CEL-NOS** | 人类 | 2022 | SRA 公开 |
| **`PRJNA1032454`** | NCBI SRA | 高通量测序（融合鉴定） | `PDGFRA` 重排 MPN-Eo 合并 t(15;16) `LUC7L::NUTM1` 融合 | **肿瘤性：MPN-Eo (`PDGFRA`)** | 人类 | 2023 | SRA 公开 |
| **`GSE80263`** (`PRJNA318521`) | NCBI GEO | Array CGH / 变异分析 | n=1；CMML 进展为 AML-M4 伴 t(4;12;6) `ETV6::PDGFRA` 重排 | **肿瘤性：`PDGFRA` 重排髓系肿瘤** | 人类 | 2016 | GEO 公开 |

### 1.3 HES / HE_US / L-HES / 肿瘤驱动反应性嗜酸性粒细胞增多转录组与蛋白组

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 对应疾病/分组 | 物种 | 发表年份 / PMID / 备注 | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GSE111789`** (`PRJNA438140`) | NCBI GEO / SRA | Bulk RNA-seq（**纯化人外周血嗜酸性粒细胞**） | n=12；3 例**未明原因高嗜酸性粒细胞增多（HE_US）**患者口服泼尼松前及用药后 30min/1h/2h 分选嗜酸性粒细胞 | **HE_US（高嗜酸性粒细胞增多核心队列）** | 人类 | 2018 / PMID `29885264`, `30512017` | GEO/SRA 公开 |
| **`GSE12079`** (`PRJNA113337`) | NCBI GEO | Microarray (`GPL570`) | n=24；分选 **L-HES** 患者异常克隆性 $\text{CD3}^-\text{CD4}^+$ Th2 细胞及对照 T 细胞（常与 Sézary 综合征 `GSE131738` 联合分析） | **L-HES（反应性嗜酸上游驱动克隆）** | 人类 | 2009 / PMID `19608752` (Roufosse et al.) | GEO 公开 |
| **`GSE211484`** (`GSE211476` + `GSE211170`) | NCBI GEO | WTE Microarray (n=96) + SNP/RNA-seq (n=2) | 伴有 t(5;7) `CDK6::IL3` 重排导致 IL-3 过表达及**肿瘤相关性反应性嗜酸性粒细胞增多**的 T-ALL 队列 | **肿瘤驱动反应性嗜酸性粒细胞增多（IL-3 介导）** | 人类 | 2025 / `PRJNA870485`, `PRJNA869310` | GEO 公开 |
| **`PXD015450`** | iProX / ProteomeXchange | 定量蛋白质组（LC-MS/MS） | 特发性 HES 皮肤受累皮损组织 vs 健康对照皮肤定量蛋白质组（发现 ECM 重塑及 HDAC2 异常） | **特发性 HES（组织受累蛋白组）** | 人类 | 2020 | iProX 公开 |
| *(无公共库编号)* | *Oncotarget* 附表 | WES + Illumina 450K DNA 甲基化（纯化嗜酸性粒细胞） | **唯一直接对比反应性 vs 克隆性/疑似克隆性 vs I-HES 纯化嗜酸性粒细胞甲基化研究**（285 个差异 CpGs / 128 个基因见原文附表） | **HE_R vs HE_N vs I-HES** | 人类 | 2015 / Andersen et al., *Oncotarget* 6(38):40588 | 论文附表 |

---

## 二、肿瘤性嗜酸性粒细胞增多机制模型与细胞系多组学（Neoplastic Models & MLN-TK）

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 驱动变异 / 模型 | 物种 | 发表年份 / PMID | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GSE15811`** | NCBI GEO | Microarray (`GPL570`) | n=12；人脐带血原代 CD34+ 造血干祖细胞转导 `ZMYM2::FGFR1`、`BCR::FGFR1`、`BCR::ABL1` 及对照 | **MLN-FGFR1 (8p11 EMS)** | 人类 | 2010 / PMID `20554971` | GEO 公开 |
| **`GSE15237`** (`PRJNA116433`) | NCBI GEO | Microarray (`GPL570`) | n=2；**EOL-1** 慢性嗜酸性粒细胞白血病细胞系伊马替尼（Imatinib）处理 4h vs 对照 | **`FIP1L1::PDGFRA` (CEL)** | 人类 | 2010 / PMID `20215436` | GEO 公开 |
| **`GSE109364`** | NCBI GEO | DNA 甲基化（EPIC 850K） | n=4；EOL-1 细胞过表达 WT / 突变型 `DNMT3A`（R882C, S714C）表观甲基化谱 | **`FIP1L1::PDGFRA` + `DNMT3A`** | 人类 | 2020 / PMID `32015320` | GEO 公开 |
| **`GSE287704`** | NCBI GEO | Bulk RNA-seq | n=6；EOL-1 细胞敲除 `JUN` 或 `JUN/ATF3` 转录组 | **EOL-1 (`FIP1L1::PDGFRA`)** | 人类 | 2025 | GEO 公开 |
| **`PRJEB86107`** | ENA / BioProject | Nanopore WGS (13.1×) + SNP Array | EOL-1 全基因组结构变异与 CNV 基准图谱 | **EOL-1 (`FIP1L1::PDGFRA`)** | 人类 | 2025 | ENA 公开 |
| **`E-MTAB-7721`** / **`GSE36139`** / **`GSE68379`** / **`PXD030304`** | ArrayExpress / GEO / PRIDE / DepMap | RNA-seq + Microarray + SNP + 450K 甲基化 + SWATH 蛋白质组 | 血液肿瘤/泛癌细胞系多组学图谱（LL-100、CCLE `GSM887007`、GDSC、ProCan-DepMapSanger、Cell Model Passports `S-CMO134`/`SIDM00277`），均包含 **EOL-1** 完整多组学基线 | **EOL-1 多组学参考基线** | 人类 | 2012–2024 | 公开 |
| **`GSE56332`** (`PRJNA242933`) | NCBI GEO | Microarray | n=9；唐氏综合征一过性白血病中 `GATA1s` 诱导嗜酸性粒细胞前体异常增殖 | **`GATA1s` 克隆性嗜酸前体增殖** | 人类 | 2014 / PMID `24336126` | GEO 公开 |
| **`GSE44810`** | NCBI GEO | Microarray | n=6；Ba/F3 细胞表达 `FIP1L1::PDGFRA` 或 `ETV6::PDGFRB` ± 伊马替尼 | **`PDGFRA/B` 融合激酶通路** | 小鼠 | 2014 / PMID `24762137` | GEO 公开 |
| **`GSE289082`** | NCBI GEO | scRNA-seq | n=3；嵌合 `FGFR1` 驱动白血病发生过程中的单细胞髓系/粒细胞图谱 | **`FGFR1` 驱动白血病** | 小鼠 | 2025 / PMID `41090761` | GEO 公开 |
| **`GSE110457`** / **`GSE48048`** / **`GSE28823`** | NCBI GEO | RNA-seq / Microarray | `FGFR1` 融合激酶（`CNTRL::FGFR1`、`ZMYM2::FGFR1` 等）干细胞白血病/淋巴瘤综合征（SCLL/EMS）转录调控网络 | **MLN-FGFR1 模型** | 小鼠 | 2012–2019 / PMID `29720732`, `23777766`, `21527531` | GEO 公开 |
| **`GSE104557`** / **`E-MTAB-13797`** | GEO / ArrayExpress | RRBS DNA 甲基化 / Smart-seq3 RNA-seq | `STAT5B` N642H（CEL-NOS 及克隆性高嗜酸常见热点突变）驱动的造血/淋巴肿瘤模型 | **`STAT5B` N642H** | 小鼠/人类 | 2023–2024 | 公开 |
| **`GSE142599`** | NCBI GEO | Bulk RNA-seq | n=18；`JAK1` A634D 功能获得性突变家族性高嗜酸性粒细胞增多模型 | **`JAK1` GOF 家族性高嗜酸** | 斑马鱼 | 2019 | GEO 公开 |

---

## 三、反应性嗜酸性粒细胞增多（HE_R）：纯化人嗜酸性粒细胞与临床疾病组学

### 3.1 纯化人嗜酸性粒细胞单细胞转录组（scRNA-seq）

| Accession | 数据库 | 建库平台/技术 | 样本/设计概况 | 疾病/反应性类型 | 物种 | 发表年份 / PMID | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GSE276583`** (`PRJNA1157872`) | NCBI GEO / SRA | 优化单细胞 scRNA-seq | n=17；健康对照外周血单个核细胞（MNC）与**纯化嗜酸性粒细胞** vs 中/重度哮喘患者嗜酸性粒细胞 | **过敏/哮喘（反应性）vs 健康** | 人类 | 2025 / PMID `40538440` | GEO/SRA 公开 |
| **`E-MTAB-14010`** (`PRJEB74921`) | ArrayExpress / ENA | **BD Rhapsody** + SUPERase-In/NxGen RNase 抑制剂 | n=6；外周血纯化人嗜酸性粒细胞（3 例健康对照 vs 3 例哮喘患者，揭示循环嗜酸性粒细胞连续可塑性） | **哮喘（反应性）vs 健康** | 人类 | 2024/2025 / PMID `38934897` (*Allergy*) | ArrayExpress/ENA 公开 |
| **`GSE256088`** (`PRJNA1078067`) | NCBI GEO / SRA | **Seq-Well / Hive CLX**（重力微孔低剪切力） | n=6；586 个来自嗜酸性食管炎（EoE）患者与对照的外周血及食管组织人嗜酸性粒细胞 | **EoE 循环 vs 组织反应性嗜酸** | 人类 | 2024 / PMID `38871184` (*JACI*) | GEO/SRA 公开 |
| **`GSE299751`** (`PRJNA1276433`) | NCBI GEO / SRA | **10x Genomics Flex**（固定探针法提高粒细胞回收） | n=6；儿童高嗜酸型 vs 低嗜酸型哮喘鼻腔灌洗液嗜酸性粒细胞与气道免疫细胞 | **高嗜酸儿童哮喘（气道）** | 人类 | 2025 / PMID `40684957` | GEO/SRA 公开 |
| **`GSE182001`** *(小鼠金标准)* | NCBI GEO | BD Rhapsody scRNA-seq | n=5；稳态（basal）vs 炎症激活态（active）嗜酸性粒细胞单细胞图谱（*Immunity* 里程碑工作） | 炎症激活嗜酸性粒细胞（参考） | 小鼠 | 2022 / PMID `36509106` | GEO 公开 |
| **`GSE295865`** *(小鼠心脏损伤)* | NCBI GEO | scRNA-seq | 高嗜酸性粒细胞增多相关心脏损伤模型单细胞图谱（CD274/PD-L1+ 浸润嗜酸与巨噬细胞互作） | 高嗜酸靶器官（心脏）损伤 | 小鼠 | 2025 / PMID `41050650` | GEO 公开 |

### 3.2 纯化人外周血嗜酸性粒细胞 Bulk 转录组（多病因反应性 + 细胞因子极化）

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 反应性病因 / 处理条件 | 物种 | 发表年份 / PMID | 访问方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`GSE65239`** (`PRJNA273485`) | NCBI GEO | Microarray (`GPL13607`) | **n=17（经典多病因反应性高嗜酸对照集）**；FACS 纯化外周血嗜酸性粒细胞：嗜酸哮喘 (4)、高嗜酸皮肤病 (3)、**寄生虫感染 (3)**、**肺曲霉病 ABPA (4)**、健康对照 (3) | **过敏 / 寄生虫 / 皮肤病 / ABPA 多病因 HE_R** | 人类 | 2015 / PMID `26524763` | GEO 公开 |
| **`PRJDB18173`** | DDBJ / SRA | Bulk RNA-seq | **n=22 实验**；ABPA/ABPM 与嗜酸性哮喘患者纯化人嗜酸性粒细胞（**与蛋白质组 `PXD052712` 配对**） | **ABPA / 嗜酸哮喘（真菌过敏）** | 人类 | 2026 | SRA 公开 |
| **`PRJNA1136664`** / **`PRJNA1136662`** | NCBI SRA | Bulk RNA-seq (+ Olink) | **n=60 实验**；健康、CRSwNP、重度哮喘纯化外周血嗜酸性粒细胞（鉴定 OSM 表达）+ 过敏原激发气道样本 | **重度哮喘 vs CRSwNP vs 健康** | 人类 | 2024 | SRA 公开 |
| **`PRJEB43464`** & **`PRJEB43462`** | ENA / BioProject | Bulk RNA-seq | n=30 (`PRJEB43464`) + n=12 (`PRJEB43462`)；抗 IL-5（美泊利珠单抗）或奥马珠单抗治疗的重度哮喘 vs 健康对照外周血嗜酸（含离体 IL-33 配对刺激） | **重度过敏性哮喘 / 抗 IL-5 调控** | 人类 | 2021 | ENA 公开 |
| **`GSE237284`** (`PRJNA994522`) | NCBI GEO / SRA | Bulk RNA-seq | n=9；轻中度 COPD vs 哮喘外周血纯化嗜酸性粒细胞转录组比较 | **COPD vs 哮喘外周嗜酸** | 人类 | 2024 | GEO/SRA 公开 |
| **`PRJNA1114930`** | NCBI SRA | Bulk RNA-seq | n=6；吸入糖皮质激素治疗的过敏性哮喘外周血嗜酸性粒细胞 | **过敏性哮喘 / 激素治疗** | 人类 | 2024 | SRA 公开 |
| **`GSE243490`** (`PRJNA1018580`) | NCBI GEO / SRA | Bulk RNA-seq | n=9；健康人外周血嗜酸性粒细胞体外诱导极化：**E0 (IL-5)** vs **E1 (IFN-γ+TNF-α)** vs **E2 (IL-4+IL-5+GM-CSF+IL-33)** | **Type 1 / Type 2 免疫极化基准** | 人类 | 2025 / PMID `41391829` | GEO/SRA 公开 |
| **`GSE128027`** (`PRJNA526069`) | NCBI GEO / SRA | Bulk RNA-seq | n=28（7 供体 × 4 条件）；静息 vs **IL-3 vs IL-5 vs GM-CSF** 刺激纯化人血嗜酸性粒细胞 | **IL-3 / IL-5 / GM-CSF 反应性驱动信号** | 人类 | 2019 / PMID `31175163` | GEO/SRA 公开 |
| **`GSE282860`** (`PRJNA1190900`) | NCBI GEO / SRA | Bulk RNA-seq | n=63；抗 IL-33（itepekimab）与抗 IL-4Rα（dupilumab）调控的人肥大细胞与嗜酸性粒细胞转录组 | **IL-33 / IL-4Rα 通路调控** | 人类 | 2025 | GEO/SRA 公开 |
| **`GSE230058`** (`PRJNA957310`) | NCBI GEO / SRA | Bulk RNA-seq | n=53；结直肠癌细胞共培养及 IL-3 激活的人嗜酸性粒细胞转录组 | **实体瘤相关反应性嗜酸（TATE）** | 人类 | 2024 | GEO/SRA 公开 |
| **`GSE264591`** (`PRJNA1103203`) | NCBI GEO / SRA | Bulk RNA-seq | n=19；暴露于食管上皮微环境后人嗜酸性粒细胞的特化转录特征 | **组织微环境特化（EoE）** | 人类 | 2024 / PMID `38723185` | GEO/SRA 公开 |
| **`PRJDB18153`–`PRJDB18183`**, **`PRJDB35543`** | DDBJ / SRA | Bulk RNA-seq 系列（13 个项目） | 标准化人纯化嗜酸性粒细胞刺激矩阵：IL-4/IL-13 (`18183`)、IFN-γ (`18153`/`18155`)、IL-33+TNF-α (`18170`)、ATRA (`18171`/`18178`)、*Aspergillus* (`18159`)、NOD2 (`18160`/`18177`)、补体 C3a/C5a (`35543`)、SCFA/丁酸 (`18172`/`18181`)、地塞米松 (`18180`)，**多数配对 jPOST 蛋白质组** | **标准化微环境/炎症刺激多组学矩阵** | 人类 | 2024–2026 | SRA 公开 |

### 3.3 典型反应性高嗜酸临床疾病队列（DRESS / EGPA / EoE / 寄生虫 / 重度哮喘）

| Accession | 数据库 | 组学类型 | 样本/设计概况 | 疾病实体 | 发表年份 / PMID |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`GSE314040`** | NCBI GEO | **BD Rhapsody scRNA-seq + VDJ** | n=4；全血、PBMC 与水疱液（活动期/治疗中/恢复期），涵盖 DRESS 及重症药疹 | **DRESS（药物反应伴嗜酸增多）** | 2025 / PMID `41264360` |
| **`GSE303872`** | NCBI GEO | scRNA-seq (PBMC) | n=2；心脏受累 DRESS 发作期 vs 治疗后 7 周 | **心脏受累 DRESS** | 2026 |
| **`GSE160369`** | NCBI GEO | Bulk RNA-seq (PBMC) | n=10；5 例抗生素所致 DRESS 患者致敏药物刺激 vs 对照 | **抗生素相关 DRESS** | 2023 |
| **`GSE144302`** | NCBI GEO | Bulk RNA-seq（肺活检） | n=7；肺部 EGPA vs 对照 | **EGPA（嗜酸性肉芽肿性多血管炎）** | 2020 |
| **`GSE325135`** | NCBI GEO | Bulk RNA-seq（全血） | n=33；ANCA 相关性血管炎（AAV）与大血管炎全血转录组 | **AAV / 血管炎全血对照** | 2026 / PMID `42883764` |
| **`PXD029759`** | iProX | 血清定量蛋白质组 | EGPA 血清生物标志物蛋白质组（鉴定 SAA1, FGA, SAP, CETP） | **EGPA 血清蛋白组** | 2022 |
| **`GSE175930`** | NCBI GEO | scRNA-seq（食管活检） | n=47；活动期/缓解期 EoE 及对照单细胞图谱 | **嗜酸性食管炎（EoE）** | 2021 / PMID `34389613` |
| **`GSE58640`** / **`GSE197702`** / **`GSE250595`** / **`GSE278888`** / **`GSE184182`** | NCBI GEO | Bulk RNA-seq / Microarray | 食管活检大样本队列（n=16–68），含家族性 EoE 与儿童局部+系统多组学 | **EoE 组织/系统转录组** | 2014–2025 |
| **`PXD062507`** | PRIDE | **配对蛋白质组 + RNA-seq** | n=35（25 EoE + 10 对照）食管上皮配对定量蛋白质组与转录组 | **EoE 多组学** | 2025 |
| **`PXD057547`** & **`PXD063487`** | PRIDE | **血浆 diaPASEF 蛋白质组 + MRM-HR 验证** | **n=410**（274 例罗阿丝虫病 *Loa loa* 感染 + 136 例阴性对照），记录与嗜酸性粒细胞计数正相关蛋白谱 | **寄生虫感染性反应性高嗜酸** | 2025 |
| **`GSE207751`** / **`GSE27011`** / **`GSE184433`** | NCBI GEO | 全血 / 痰液 RNA-seq / 芯片 | n=56 (`GSE207751` IMSA 队列)、n=54 (`GSE27011`)、n=46 (`GSE184433` SARP 激素反应) | **嗜酸性重度哮喘** | 2011–2022 |
| **`GSE26934`** | NCBI GEO | Microarray | n=6；L-色氨酸相关嗜酸性粒细胞增多-肌痛综合征（EMS） | **毒素/药物诱发高嗜酸（EMS）** | 2012 / PMID `21702023` |

---

## 四、发育图谱、表观甲基化、非编码 RNA、蛋白质组与代谢组参考集

### 4.1 正常人骨髓嗜酸性粒细胞发育与造血图谱（Eosinophilopoiesis Baseline）

| Accession | 数据库 | 组学类型 | 核心内容 | 发表年份 / PMID |
| :--- | :--- | :--- | :--- | :--- |
| **`GSE229822`** / **`E-MTAB-12894`** / **`PRJEB61383`** *(SuperSeries `GSE249011`)* | GEO / ArrayExpress | Bulk RNA-seq (n=12) + 小鼠 IL-33/抗 IL-5 (`GSE229824`, `GSE248712`) | **健康人骨髓嗜酸性粒细胞 4 个成熟阶段（Stage I–IV）FACS 分选转录组**——鉴别肿瘤性分化阻滞与正常成熟轨迹的关键参考！ | 2024/2025 / PMID `38776917` |
| **`GSE120221`** / **`GSE137864`** / **`GSE113046`** | NCBI GEO | 骨髓 scRNA-seq + CyTOF / Bulk | 健康成人骨髓单细胞参考（n=25, `GSE120221` 被 2026 HES/CEL 研究 `PRJCA055127` 直接用作正常骨髓基线）、成人 HSPC (`GSE137864`)、人髓系分化双路径 (`GSE113046`, n=320) | 2018–2020 |
| **`GSE54667`** / **`GSE138609`** / **`GSE148907`** / **`GSE200826`** | NCBI GEO | Microarray / RNA-seq | 脐血 CD34+ 体外定向分化嗜酸性粒细胞 (`GSE54667`, `GSE138609`)、hPSC 来源嗜酸性粒细胞 (`GSE148907`)、HL-60 clone 15 分化模型 (`GSE200826`) | 2016–2022 |

### 4.2 DNA 甲基化、非编码 RNA、蛋白质组与代谢组参考集

| 组学维度 | Accession | 数据库 | 核心内容 | 发表年份 / PMID |
| :--- | :--- | :--- | :--- | :--- |
| **DNA 甲基化（纯化血细胞/去卷积）** | **`GSE167998`** *(SuperSeries `GSE181034`)* | NCBI GEO | `FlowSorted.BloodExtended.EPIC`（EPIC 850K, n=68），含纯化人外周血嗜酸性粒细胞（n=4）及 12 种血细胞参考库 | 2022 / PMID `35140201` |
| **DNA 甲基化（纯化血细胞）** | **`GSE35069`** / **`GSE54647`** | NCBI GEO | 450K (`GSE35069`, n=60) 与 GoldenGate (`GSE54647`, n=158) 纯化人外周血白细胞（含嗜酸性粒细胞）甲基化基准 | 2012–2014 / PMID `22848472`, `24598480` |
| **5hmC / cfDNA 甲基化** | **`GSE70519`** / **`GSE275452`** | NCBI GEO | 人外周血各白细胞亚群 5hmC 谱 (`GSE70519`)；循环嗜酸性粒细胞 cfDNA 甲基化标志物 (`GSE275452`) | 2016 / 2025 |
| **小 RNA / miRNA 图谱** | **`GSE225872`** (`miR-Blood`) / **`GSE28492`** | NCBI GEO | `miR-Blood`（n=591, 含纯化人嗜酸性粒细胞 small RNA-seq）及 9 种血细胞配对 mRNA+miRNA (`GSE28492`, n=156) | 2024 (PMID `38307869`) / 2012 |
| **纯化嗜酸细胞因子/磷酸化蛋白质组** | **`PXD004043`** | PRIDE | 人外周血嗜酸性粒细胞经 8 种细胞因子（IL-5、IL-3、GM-CSF 等）时间梯度刺激的蛋白质组 + 磷酸化蛋白质组 | 2017 |
| **纯化嗜酸疾病与刺激蛋白质组矩阵** | **`PXD052712`** (ABPA/哮喘), **`PXD052550`** (ACO/eCOPD), **`PXD052200`** (IL-4+IL-5), **`PXD052615`** (IFN-γ+IL-5), **`PXD052645`** (曲霉+IL-5), **`PXD052647`** (NOD2), **`PXD052708`** (IL-33+TNF-α), **`PXD052710`** (ATRA), **`PXD065418`** (丁酸) | jPOST | 日本团队构建的纯化人嗜酸性粒细胞疾病/微环境蛋白质组矩阵（**多数与 `PRJDB18153`–`PRJDB18183` RNA-seq 配对**） | 2024–2026 |
| **细胞外囊泡 / 分化蛋白质组** | **`PXD046108`** / **`PXD057747`** / **`PXD029793`** | PRIDE | 人嗜酸性粒细胞 vs 中性粒细胞 vs Th1/2/17 小细胞外囊泡 SWATH 蛋白组 (`PXD046108`)；原代人嗜酸 vs HL-60 cl.15 (`PXD057747`)；抗 IL-5/IL-5R 治疗前后血清蛋白组 (`PXD029793`) | 2022–2025 |
| **代谢组学** | **`MTBLS13001`** | MetaboLights | 过敏性气道炎症中溶酶体酸化/Cathepsin L 通过 ARG1 精氨酸代谢激活嗜酸性粒细胞的代谢组数据 | 2025 |

---

## 五、方法学综述与整合分析建议

### 5.1 必读方法学/数据汇总文献
- **Chhiba & Kuang (2024, *J Leukoc Biol*, `PMC11602342`)**：*Advancing toward a unified eosinophil signature from transcriptional profiling* — 系统整理了 2001–2024 年 63 项人/鼠嗜酸性粒细胞转录组研究的完整编号清单（见 Supplementary Table 1）。
- ***Guidelines for single-cell RNA sequencing analysis of eosinophils* (2026, *J Leukoc Biol*)**：系统评估了人嗜酸性粒细胞 scRNA-seq 低 UMI、高 dropout 问题，推荐采用 **含内含子比对（intron-inclusive alignment）** 与专用嗜酸性粒细胞特征基因集（*CLC*, *PRG2*, *EPX*, *RNASE2/3*, *CCR3*, *IL5RA*, *SIGLEC8*, *SMPD3*）进行注释，并整合评述了 `GSE256088`、`GSE175930`、`GSE276583`、`E-MTAB-14010` 等核心队列。

### 5.2 面向“反应性 vs 肿瘤性嗜酸性粒细胞增多”课题的数据组合策略
1. **单细胞成熟轨迹与克隆异常对比（推荐优先）**：
   - 将 **HES/CEL 骨髓+外周血单细胞 (`PRJCA055127`)** + **健康人骨髓参考 (`GSE120221`)** + **骨髓 4 阶段嗜酸发育参考 (`GSE229822`)** 作为“肿瘤性/克隆性异常发育轴”；
   - 联合 **纯化人反应性嗜酸单细胞 (`GSE276583`, `E-MTAB-14010`, `GSE256088`, `GSE299751`)** 与 **L-HES vs I-HES (`PRJNA1259076`)**、**DRESS (`GSE314040`)** 作为“外周反应性激活轴”，解析成熟阻滞/异常祖细胞程序与外周细胞因子极化程序（`GSE243490`, `GSE128027`）的分子分界。
2. **Bulk 跨队列标志物挖掘与验证**：
   - 反应性端：`GSE65239`（4 种反应性病因）+ `PRJDB18173` + `PRJNA1136664` + `PRJEB43464` + `GSE237284` + `GSE111789` (HE_US 基线)。
   - 肿瘤性端：`GSE15811` (CD34+ FGFR1)、`GSE15237`/`GSE287704`/`E-MTAB-7721` (EOL-1 `FIP1L1::PDGFRA`)、`GSE56332` (`GATA1s`)，并结合 `GSE229822` Stage I–IV 发育特征扣除成熟度混杂。
   - **重要提醒**：跨平台/跨细胞类型（如原代外周血嗜酸 vs CD34+/EOL-1 细胞系）直接做差异分析存在强批次与成熟度混杂，建议采用 **通路/调控子活性评分（AUCell / GSVA / DoRothEA / SCENIC）**、**发育阶段投影** 以及 **外周血细胞去卷积（基于 `GSE167998`/`GSE229822`）**，并在自有临床队列中做靶向验证。
3. **基因组与表观维度补充**：
   - 克隆突变与结构变异参考：`phs003180.v1.p1` (WGS)、`PRJNA398726` (I-HES 靶向外显子)、`GSE182820` (`PDGFRB`)、`GSE185446` (MLN-TK 纳米孔)、`PRJNA966196`（分选嗜酸克隆溯源设计范本）。
   - 表观甲基化：以 `GSE167998`/`GSE35069` 作为正常嗜酸性粒细胞甲基化基线，对照 Andersen 2015（285 CpGs 附表）与 `GSE109364`（EOL-1 甲基化）。
