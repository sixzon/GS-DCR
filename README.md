# GS-DCR 跨资产组合尾部风险研究原型

从上一交易日已公布的信息生成下一交易日的联合收益情景，将同一批情景投影到多组权重，分别校准 VaR 和尾部分位数阶梯，最后用当日实现损失更新状态。项目包含真实 ETF 回测、可控漂移实验和 BTC/ETH 高频对照。

结果入口为 [实验报告](RESULTS.md)、[离线交互看板](results/dashboard.html) 和[运行前确定的主实验口径](PROTOCOL.md)。

## 方案分析与代码框架

| 研究路线 | 代码入口 | 需要区分的问题 |
|---|---|---|
| 数据、切分、组合 | `gs_dcr/data.py`、`scripts/fetch_data.py` | 日收益取复权价格变化，宏观输入为上一交易日 VIX 对数收盘值。固定股债权重和 Dirichlet 权重每日再平衡。风险平价以协方差矩阵求等风险贡献，动量多空维持单位总敞口。 |
| G1 联合扩散 | `gs_dcr/diffusion.py` | EWMA 波动过滤、训练窗白化、过去波动和 VIX 条件、左尾加权、velocity 目标、6 步确定性反向采样。全样本使用小型联合 MLP；带资产嵌入和条件 LayerNorm 的 DiT 在疫情窗口单独标定。 |
| G2 外部生成器 | `gs_dcr/crypto.py`、`scripts/fetch_kronos.py` | 固定 Kronos-mini 和分词器修订版，逐资产保留随机路径，以已实现结果在历史预测分布里的 PIT 拟合 t-copula 相关性，按秩重排。官方 `sample_count` 会在内部取均值，这里使用独立 batch 槽保留每条路径。 |
| G3 经典生成器 | `gs_dcr/engines.py` | HS 使用最近 1,000 个历史向量；FHS 以方差目标化的 GARCH(1,1) 高斯准似然拟合各资产，整行重采标准化残差；DCC 使用相同波动过滤，固定相关动态参数与 6 自由度 t 创新。FHS-POT 对组合损失的上方 10% 拟合 GPD。 |
| 在线校准与消融 | `gs_dcr/calibration.py`、`gs_dcr/feedback.py` | `aci` 表示固定步长的损失阈值跟踪，`residual_aci` 是单独的 ACI 名义误差率递推。门控版根据上期超限的证据切换步长；`experts` 是带固定份额的 FACI 型三学习率聚合。另有带预测项和截断正切积分器的 PID 对照。 |
| 直接预测与状态对照 | `gs_dcr/comparators.py`、`gs_dcr/direct.py`、`gs_dcr/realized.py` | 等权组合增加 CAViaR-SAV、LightGBM 分位数、Transformer 分位数及 TCP 型校准、单因子 GAS-FZ、时间加权与 RWC 型缓冲，并对 G1 增加前向 HMM 状态概率。分钟数据额外支持带量测方程的 Realized-GARCH。 |
| 回测、显著性与经济检验 | `gs_dcr/run.py`、`gs_dcr/evaluate.py`、`gs_dcr/inference.py` | 扩展窗口重新拟合，预测后反馈。统计包括 UC/独立性/条件覆盖、4 阶 DQ、pinball、FZ0、Z1/Z2、250 日滚动覆盖、区间恢复、HAC-DM、配对块自助法、Holm、MCS、绝对与比较 e 回测。经济回放单列换手与成本。 |
| 结果复核 | `gs_dcr/figures.py`、`gs_dcr/report.py`、`tests/` | 所有图表使用落地的逐日预测。HTML 可切换生成器、校准、组合、水平，颜色随系统主题切换。测试覆盖未来数据扰动、重训边界、积分、协方差风险平价、门控反馈和 copula 保边际。 |

### 时间顺序与方法边界

- 第 t 行记录前收盘到当期收盘的简单收益。训练切片为 `[:t]`，每 252 个观测扩窗重训，G1 热启动。生成 `N × 资产数` 一步联合收益，乘以 `资产数 × 组合数` 的权重矩阵后取负值得到情景损失。预测日的波动、权重和步长都通过前期信息计算。报告中的压力期标签只用来分组。
- VaR 对应损失的上尾。ES 对每个目标水平至 1 的分位数按概率宽度做梯形积分。通过单调投影消除分位数交叉，99.9% 至 100% 的最后一段沿用原始情景的尾部间距。500 条情景不足以直接辨识千分之一尾部，因此报告情景数消融。POT 与 GAS 的 ES 直接取模型公式。
- 门控累计超限似然比，从历史低点重启。阈值为 4，学习率由 0.08 切至 0.32。该信号服务于步长选择。另算的 ES e 回测使用独立的检验统计量。状态投影、有限情景数和时变步长意味着本实现需要直接验证校准表现，不能把标准 ACI 定理自动移植成局部覆盖或 ES 保证。[ACI](https://arxiv.org/abs/2106.00170) · [ES e 回测](https://arxiv.org/abs/2209.00991)
- 绝对 ES 检验使用超额损失除以尾概率与 ES–VaR 间距。间距退化时标为缺失并记录有效天数。比较 e 回测使用一半次齐次联合评分；主组合无杠杆、只做多，简单损失的事前上界为 1，取损失差在两模型 VaR 与上边界上的最大绝对值作可预测归一化。每个压力窗口重新起算，跨窗口最高值是分段诊断。[比较 e 回测](https://arxiv.org/abs/2511.05840)
- 收盘后的 VIX 日值与 ETF 复权序列适合事后研究。选择已存续 ETF 有幸存者偏差，复权价格是最新历史快照。经济回放假设按参考收盘价成交，未模拟公布延迟、冲击或买卖价差。原始主实验仅用滞后 VIX。补充实验接入 ALFRED 五条序列的可用历史版本，按交易日记录可用性。
- 生成质量使用每个预测日起抽一个条件样本拼成的序列，计算分位数、Hill、平方收益 ACF、杠杆相关与跨资产相关矩阵。时间增强的五步路径另算二阶截断 signature 线性核的经验 MMD²。这里评价给定已实现历史的一步情景，长期自由生成路径需要另行实验。

## 数据与复现

推荐 Python 3.12。直接在项目根目录运行。常规实验不需要联网获取数据。固定版本的行情与分钟归档已放在 `data/` 下。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py --verify
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
python -m gs_dcr.run --out results/main --h2
python -m gs_dcr.comparators results/main
python -m gs_dcr.direct results/main
python -m gs_dcr.feedback results/main
python -m gs_dcr.evaluate results/main
python -m gs_dcr.inference results/main
python -m gs_dcr.figures results/main
python -m gs_dcr.report results/main results/dashboard.html
```

较小的运行可使用 `python -m gs_dcr.run --synthetic --engines hs fhs --seeds 11 --days 80 --out results/smoke`。自有日频数据可传 `--prices FILE --assets SPY IEF GLD --macro '^VIX' --start 2015-01-01`。CSV 第一列为严格递增的唯一日期，其余列为正的复权价格。没有宏观条件时显式传 `--macro ''`。资产共同上市后的内部缺口会触发错误。首行用于差分，可评分起点至少需要 126 个历史收益和两个资产。

```bash
python -m gs_dcr.run --synthetic --out results/synthetic
python -m gs_dcr.run --scenarios 500 --engines g1 fhs --seeds 11 --out results/n500
python -m gs_dcr.run --scenarios 2000 --engines g1 fhs --seeds 11 --out results/n2000
python -m gs_dcr.run --start 2020-02-03 --days 62 --engines g1dit g1 fhs --seeds 11 --scenarios 500 --out results/dit_covid
python -m gs_dcr.crypto --minutes 15 --bars 768 --out results/crypto15_long
python -m gs_dcr.crypto --minutes 60 --bars 192 --out results/crypto60
python -m gs_dcr.evaluate results/synthetic results/n500 results/n2000 results/dit_covid results/crypto15_long results/crypto60
```

高频 Kronos 对照需要固定权重和扩展依赖。模型修订号已写入下载脚本。两个固定版本均在 2025-09-09 前后公开，实验只评估 2025 年 10 月，32 个已实现的预测时点先用于 PIT 预热。CPU 推理保留 500 条路径，运行这一小段明显慢于日频轻量扩散。[官方模型库](https://github.com/shiyu-coder/Kronos) · [固定模型修订](https://huggingface.co/NeoQuasar/Kronos-mini/tree/f4e68697d9d5aed55cef5c96aabc3376bcad9f81)

```bash
pip install -r requirements-kronos.txt
python scripts/fetch_kronos.py external/kronos
python -m gs_dcr.crypto --minutes 15 --bars 96 --paths 500 --kronos-dir external/kronos --out results/crypto15
python -m gs_dcr.evaluate results/crypto15
```

ETF 快照来自数据维护者发布的 Yahoo 日频复权价缓存；Yahoo 接口在本次运行时限流。12 只 ETF 在 2005 年已有交集，可包含股指、行业、国债、信用债和黄金。高频来源为 Binance 官方 2025-10 现货分钟归档，UTC 右端点为完整 bar 的可见时点，跨频率评估独立于美股交易日历。下载脚本校验三份输入的 SHA-256。[固定 ETF 快照](https://github.com/manisahni/marketdata/tree/05fee83dc091e75cd27d03bd813432298246c4a9) · [Binance 归档说明](https://github.com/binance/binance-public-data)

## 如何读取结果

各目录的 `manifest.json` 记录数据来源或摘要、切分和情景数。`生成器-种子.parquet` 保存 date、portfolio、mode、level、loss、var、es、预测时的 gamma 与 log_gate、压力标签。`portfolios.npz` 保留交易时点权重和实现收益。运行时相同配置会重算指定生成器与种子；不同切分使用单独目录。

`summary.csv` 按种子、组合、水平、阶段报告；`h1.csv`、`h2.csv`、`comparative_e.csv` 保存主检验。`mcs.csv`、`coverage_ci.csv` 对主种子等权组合按日期联合重采样。`quality.csv`、`economic.csv` 与 `recovery.csv` 分别是生成质量、经济回放和压力后恢复。`recovery` 要求 250 日超限率连续 5 日回到目标 ±1 个百分点，空值表示观察期内未达到。99% VaR 回测中的绿黄红区仅按 250 天超限数分箱。高频目录中 `days` 表示 bar 数。

研究批处理已包含 1990 年代指数预训练和可下载的五项宏观历史版本。独立生产服务、逐日状态库及正式监管资本计算仍属后续工作。

## 补充实验的复现

全期 DiT、早期指数预训练、历史版本宏观条件和日频 ETF Kronos 对照使用原有的 12 只 ETF、5 类组合、3 个水平及种子 11/29/47。新增数据快照位于 `data/extension/`。联网重新取数时，数据提供方可能改写历史或滚动公开区间；复核本批结果可直接使用所附快照。

```bash
python scripts/fetch_extension.py indices
python scripts/fetch_extension.py etf
python scripts/fetch_extension.py vintages --root data/extension/official
python -m gs_dcr.vintages
for seed in 11 29 47; do
  python -m gs_dcr.run --engines g1dit --seeds "$seed" --out "results/dit_full_seed$seed"
  for experiment in pretrain macro combined; do
    python -m gs_dcr.extension "$experiment" --seed "$seed" --out "results/extended_$experiment$seed"
  done
  python -m gs_dcr.extension combined --backbone dit --seed "$seed" --out "results/extended_dit$seed"
  python -m gs_dcr.extension kronos --model-dir external/kronos --seed "$seed" --out "results/extended_kronos$seed"
done
python -m gs_dcr.extension_report
```

- **长历史预训练。** 使用 12 条真实股票指数收盘序列，先计算各地单交易日收益，再取同期交集。1994-05-09 至 2004-12-30 共 2,349 行。跨域预训练迁移网络参数与优化器状态，进入 ETF 训练段时重估波动、白化和条件标准化参数。首次 ETF 微调仍使用与冷启动相同的 420 个更新步。预训练使用固定的指数列顺序映射到 ETF 通道，跨域轴顺序可能影响效果。
- **宏观版本。** 从联储官方表单分批取实时区间。每个预测原点使用截至上一交易日前一自然日的最新可用观测，保守处理只有日期的发布时间。除原有滞后 VIX 外，加五条档案数值及可用性指示。首次发布前编码为零并显式记录缺失；每个值的观测日、版本日及查询截止日保存到 `macro_audit.parquet` 中。FRED 规定高收益利差从 2026 年 4 月起公开历史仅含近三年。[ALFRED 输出定义](https://alfred.stlouisfed.org/help/downloaddata) · [高收益利差序列说明](https://fred.stlouisfed.org/series/BAMLH0A0HYM2)
- **日频 Kronos。** 使用同一 ETF 复权收盘序列校准 Yahoo OHLC 的价格单位，保留市场成交量，成交额使用 OHLC 均价乘成交量近似。每个边际使用 24 个历史交易日、真实冻结权重和 500 次随机采样。同一日期的抽样共享因果历史前缀，首个预测会把末位解码与固定版本的官方完整解码作数值对照。各资产的边际样本在 `kronos_cache` 按配置落盘，可在中断后复用。32 个发布日期之后的预测日先用于 PIT 预热，之后才开始评分；匹配的扩散与 FHS 基线同日开始在线校准。

### 扩展样本与实验矩阵

补充实验沿用原有 ETF 收盘价快照、主种子 11 及复测种子 29 和 47。结果在 `results/completion` 下。复现日历对齐时需要安装 `exchange-calendars`；涉及 Kronos 的命令还需要已固定版本的模型、tokenizer 与原仓库依赖。以下命令使用项目根目录作为工作目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/fetch_completion.py
python scripts/align_completion.py
assets="DBC EEM EFA GLD HYG IEF IWM LQD QQQ SHY SPY TIP TLT UUP VNQ XLB XLE XLF XLI XLK XLP XLU XLV XLY"
python -m gs_dcr.run --assets $assets --out results/completion/etf24
python -m gs_dcr.run --prices data/completion/cross_market.csv --start 2020-01-01 --assets $assets USO BTCUSDT --out results/completion/cross_long
python -m gs_dcr.run --prices data/completion/cross_market_dxy.csv --start 2025-10-24 --assets $assets USO BTCUSDT DXY --out results/completion/cross_dxy
python -m gs_dcr.run --skip-incomplete --prices data/completion/cross_market_wti.csv --start 2025-10-24 --assets $assets USO BTCUSDT DXY WTI --out results/completion/cross_wti
for kind in ff5 hmm mamba; do python -m gs_dcr.daily_ablation "$kind"; done
for group in comparators direct feedback; do python -m gs_dcr.portfolio_suite "$group"; done
python -m gs_dcr.etf_realized
for minutes in 15 60; do
    python -m gs_dcr.crypto_months base --minutes "$minutes"
    python -m gs_dcr.crypto_months kronos --minutes "$minutes"
done
for engine in g1 g1dit; do
    out=mlp_matched
    if [ "$engine" = g1dit ]; then out=dit_matched; fi
    python -m gs_dcr.run --start 2025-10-24 --engines "$engine" --scenarios 500 --h2 --out "results/completion/$out"
done
python -m gs_dcr.run --engines g1 --h2 --seeds 29 47 --out results/completion/h2_mlp
for n in 500 2000; do
    python -m gs_dcr.run --engines g1 fhs dcc --scenarios "$n" --seeds 29 47 --out "results/completion/n$n"
    python -m gs_dcr.run --engines dcc --scenarios "$n" --seeds 11 --out "results/completion/n$n"
done
python -m gs_dcr.dit_paths
python -m gs_dcr.kronos_suite lora
python -m gs_dcr.kronos_suite h2
python -m gs_dcr.allocation
python -m gs_dcr.capital_proxy
python -m gs_dcr.completion_report --require-complete
python -m gs_dcr.completion_figures
```

- **市场对齐**。长样本将 24 只 ETF、原油 ETF USO 与 BTCUSDT 在纽约证券交易所实际收盘时刻对齐，UUP 提供美元敞口。短样本另外纳入美元指数 DXY，使用收盘时刻刚结束的指数小时线。提前收市使用短交易时段末根 bar。原始数据有缺口的早期 BTC 时段记录于对齐程序输出，长样本保留最后一次缺口以后的连续交易日。BTC 计价单位为 USDT。另有 28 资产样本加入 NYMEX 近月 WTI 期货的纽约收盘小时报价。原油连续合约使用供应商的换月序列，每个缺失收盘同时剔除相邻两段收益。
- **高频**。9 月分钟线用于预热，10、11 月完整计分；每根 bar 的标签为右端时刻，归属月份按开盘计算。所有模型在相同的 5,856 根 15 分钟 bar 或 1,464 根小时 bar 接收实际收益。日频 ETF 的 Realized-GARCH 用真实小时收盘构造隔夜和盘中组合变差，含盘首与盘末成交价；缺失盘中报价沿用当日上一笔。逐日覆盖和另外计算的 5 分钟变差存于 `etf_realized`。
- **条件变量与模型**。五因子采用 French 2026 年 9 月 CRSP 版本，按观测日延迟 45 个自然日。该消融使用修订后档案，实际逐日发布版本未获验证。HMM 使用预测前已知的波动率。直接预测器和反馈基线按组合复测，组合历史最初 126 日采用等权起步。Mamba 风格骨干采用输入依赖的选择性状态空间层、因果深度卷积与资产嵌入。LoRA 冻结 Kronos-mini 和 tokenizer，限于 ETF 历史窗口训练秩 4 的注意力 Q、V 适配器，训练目标的日期全部早于 PIT 预热起点。
- **情景与组合**。同一 DiT 的 500、1,000、2,000 情景使用嵌套抽样，1,000 路径另为每个组合独立抽样。Kronos 在 500 路径的 H2 中逐组合重新抽边际并耦合，另以新抽样的前 1,000 或 2,000 条做路径敏感性。单资产、单时点相同离散 token 对只解码一次，保留重复抽中的次数。所有 H2 都用同一交易日的损失配对，分别报告三个置信水平、三个种子，单种子和水平内对五个组合给出同时上界。
- **经济回放**。以过去 252 日均值为收益目标，12 只 ETF 允许持有现金，现金收益为零；单资产上限 30%，日频 97.5% 情景 CVaR 预算为净值的 1.5%。门控版本使用历史上一期已选择风险篮子的单位敞口分位数校准并施加下一期缓冲。0、5、10 bp 费用按成交的 ETF 名义金额计提。净值与实际交易额的费用核算见 `allocation/net_returns.parquet`。另按旧版 Basel 的 10 日 99% VaR 加压力 VaR 结构做研究性对比，固定 2008-07 至 2009-06 压力窗口、60 日均值与倍数 3，仅计算从公开行情可重现的部分。[历史条款](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/30/inforce/2019-12-15/published/2019-12-15)


本次 CPU 批次还提供两种可选的 FP32 加速实现。它们用于 12 资产的 DiT 和选择性状态空间网络，每次重训后都会在同一批初始噪声上与 PyTorch 逐路径核对。Linux/glibc 且 CPU 支持 AVX-512F 时可在上述实验命令前设置以下环境变量。其他平台可直接执行上方命令，使用 PyTorch。

```bash
g++ -O3 -mavx512f -mfma -fPIC -shared gs_dcr/native/dit_avx512.cpp -o /tmp/gsdcr-dit.so -lm
g++ -O3 -mavx512f -mfma -fPIC -shared gs_dcr/native/ssm_avx512.cpp -o /tmp/gsdcr-ssm.so -lm
export GSDCR_DIT_LIBRARY=/tmp/gsdcr-dit.so GSDCR_SSM_LIBRARY=/tmp/gsdcr-ssm.so
export GSDCR_KRONOS_DIR=/tmp/gsdcr-model
```
