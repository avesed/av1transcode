// The single table of every knob this UI can edit: the optimizer form, the GPU
// form, and the preset editor all render from here, and tests/test_core.py
// greps this file for F("<key>" to prove no optimizer field has quietly fallen
// out of the frontend.
//
// It lived inside settings.html until this file existed, which is how max_crf
// and probe_dataset came to be drawn on the GPU card that cannot save them:
// PUT /api/settings/gpu accepts _GPU_KEYS only, the optimizer form posted only
// its own groups, and nothing on either side said the two keys fell between.
// They are in the optimizer groups now (api.py did not have to change).

// F(key, label, help, opts) -> the field.
//
//   help     one line, layer 1: the operating conclusion - what to do, or why
//            the default is the default. Never a definition.
//   note     the measured writeup, verbatim, behind a <details> in layer 2.
//            Splitting a long help is the one edit that can lose a measurement,
//            so note holds the ORIGINAL TEXT WHOLE rather than a rewrite of it.
//   summary  the <details> label, which names what is inside it - the sample,
//            the incident - so it can be skipped without being opened.
// Every field in OPT_GROUPS and GPU_FIELDS gets a 说明 › link to its entry on
// docs.html (settings.js docAnchor); adding a field here means adding that
// entry too, or tests/test_core.py fails.
const F = (key, label, help, o = {}) => ({ key, label, help, type: "number", ...o });

const OPT_GROUPS = [
  { id: "grp-detect", name: "分镜", note: "先把源切成镜头，后面所有探测和编码都按镜头进行", fields: [
    F("scenedetect_engine", "分镜引擎", "scdet 是 ffmpeg 内建滤镜，一趟读完不落盘；pyscenedetect 是旧路径。", { type: "select", options: [["scdet", "scdet"], ["pyscenedetect", "pyscenedetect"]] }),
    F("scdet_threshold", "切点门限", "scdet 的场景变化分数，0-100，越低越敏感。暗场里的真切点只有 1.6-3.9 分，别调高；误切交给下一项。", { step: 0.1, min: 0, max: 100 }),
    F("scdet_settle", "切点后回落", "后 3 帧的画面变化都要回落到切点帧的这个比例以下才算切点，去掉镜头平移、闪光、前景经过这类误切；0 = 关闭。", {
      step: 0.05, min: 0, max: 1,
      summary: "展开：五种片源逐帧标注的结果",
      note: "scdet 的分数只往前看（切点帧和前一帧的差），镜头平移起步、闪光、前景有人经过和真正的换镜头在切点那一帧长得一样；区别在后面几帧：真换镜头之后新镜头是稳的，其余几种还在变。1080p 蓝光和 4K 暗场蓝光两集共 180 个标注切点：只用门限 1.5 保住全部 138 个真切点，但 42 个同一镜头被切开的误切放进了 40 个；加上回落检查（0.6）保住 136 个、误切只剩 6 个；把门限提到 3.0 只保住 105 个真切点。在没参与调参的 4K 动作剧、4K 情景喜剧、动画上，它去掉的多是闪光、动态模糊、前景遮挡、动画特效，补回来的几乎都是被前一两帧误切挡住的真切点。仍会错的：切进极快的镜头（动作剧每集 2-3 个）、画面里烧录的字幕换行。看后 3 帧而不是 1 帧，是因为动画一拍二、一拍三时每张画后面都会“稳”一帧。" }),
    F("scenedetect_threshold", "灵敏度", "pyscenedetect 的内容差分阈值，越高分镜越少。", { step: 0.5, min: 0 }),
    F("scenedetect_scale", "检测前缩放", "只为提速；空 = 原生分辨率。实测 540p 和原生选出的切点一样。", { type: "text" }),
    F("min_scene_len", "最小镜头", "短于此帧数不切。", { min: 0, unit: "帧" }),
    F("min_shot_frames", "合并短镜头", "短于此帧数并入相邻镜头；0 = 不合并。", { min: 0, unit: "帧" }),
    F("max_shots", "镜头数上限", "超出时合并最短的镜头。", { min: 1 }),
  ]},
  { id: "grp-probe", name: "探测", note: "每个镜头在源分辨率下用快速 preset 编几个 CRF，量出它自己的质量曲线", fields: [
    F("probe_crfs", "CRF 网格", "逗号分隔的整数，从这里出发二分。", { type: "csv", wide: true }),
    F("probe_encoder", "探测编码器", "默认 svt。qsv+svt 探测阶段快 27%，交付的 CRF 仍由 SVT 量出来。", {
      type: "select", options: [["svt", "svt：原有路径"], ["qsv", "qsv：GPU 探测 + 映射"], ["qsv+svt", "qsv+svt：GPU 预测 + SVT 核验"]],
      summary: "展开实测数据（三段 4K DV，912 个镜头）",
      note: "svt = 原有路径。qsv = 在显卡上探测（VA-API 解码进硬件 AV1 编码器），再用逐作业标定把质量索引映射回 SVT 的 CRF。实测一次 300 帧 4K 探测 16.4 CPU 秒对 88.3 秒，省下的预算可以放开探测窗口——而窗口截断正是今天预测误差的最大来源。映射不可靠时会整个作业或逐镜头退回 SVT。qsv+svt = 同样的显卡工作换一种用法：映射出来的 CRF 只决定从哪里开始探，交付的 CRF 仍然来自 SVT 探测，所以映射错了只多花一次探测而不会交付没量过的值；那条线还会拿每个核验过的镜头继续修正。实测（生产作业形态、零拷贝打分开启，三段 4K 杜比视界片段共 912 个镜头）：探测阶段比 svt 快 23%、23%、33%，合计 27%；每镜头 SVT 探测 3.8–3.9 次降到 2.3–2.6 次，另加 2 次显卡探测；选出的 CRF 与 svt 相差不超过 1 的镜头占 96–100%，没有相差超过 2 的；整卡显存峰值高 1–2 GB。零拷贝上线前同样的设计只打平。" }),
    F("gpu_probe_qs", "QSV 质量网格", "QSV 侧扫描的质量索引，作用同 CRF 网格。av1_qsv 在 4K 上约 50 以上饱和。", { type: "csv", wide: true }),
    F("gpu_probe_anchors", "标定锚点镜头数", "同时用两条路探测、用来拟合映射的镜头数。它们用的是自己的 SVT 结果，不是白跑的。", { min: 4, max: 200 }),
    F("gpu_probe_max_residual", "放弃映射的残差上限", "标定的留一残差超过这么多 CRF 就整个作业退回 SVT。按 0.24 VMAF/CRF，默认约合 0.5 VMAF。", { step: 0.1, min: 0.1, max: 20 }),
    F("gpu_probe_max_q_margin", "逐镜头弃权余量", "质量索引超出锚点范围这么多的镜头改用 SVT 探测，用来兜住外推失效的容易镜头。", { step: 0.1, min: 0, max: 20 }),
    F("gpu_probe_preset", "QSV 编码 preset", "0-7，越小越慢越好。映射就是在 4 上标定的。", { min: 0, max: 7 }),
    F("probe_bracket_width", "二分停止宽度", "目标所在区间窄于此就停；0 = 跑完整网格。", { min: 0 }),
    F("probe_preset", "探测速度", "SVT-AV1 preset，比正式编码快；4K 下 SVT 自动降到 9。", { min: 0, max: 13 }),
    F("probe_max_frames", "探测窗口", "每镜头最多探测这么多连续帧，超长镜头取中间一段。", { min: 24, unit: "帧" }),
    F("probing_rate", "抽帧", "每隔 n 帧探测一帧。大于 1 会低估质量，建议 1。", { min: 1, max: 10 }),
    F("probe_scale", "探测分辨率", "留空 = 源分辨率。填了等于在另一个分辨率上量曲线，CRF 会失真。", { type: "text" }),
    F("probe_crf_offset", "CRF 补偿", "探测 preset 快、会低估成品质量，正值把这部分换回体积。校验阶段会报出实际偏差。", { step: 0.5 }),
    F("min_crf", "CRF 下限", "目标达不到时兜底，防文件变大；0 = 网格最小值。", { min: 0, max: 63 }),
    F("max_crf", "CRF 上限", "0 = probe_crfs 的顶端。它管能交付什么，probe_crfs 管去哪里看。", {
      min: 0, max: 63,
      summary: "展开：为什么探测范围和交付范围要分开",
      note: "交付 CRF 的硬上限，0 = probe_crfs 的顶端；min_crf 的镜像。它让\u201c探测范围\u201d和\u201c交付范围\u201d成为两件事：probe_crfs 管去哪看，min_crf/max_crf 管能发什么。分开之后放宽探测范围几乎不花钱，而探到极端值不等于会用极端值。" }),
    F("crf_smoothing", "相邻镜头 CRF 平滑", "默认关。开启后只压低 CRF、不会让镜头低于目标，代价是体积。", {
      type: "bool",
      summary: "展开：整集对照，平滑 vs 不平滑",
      note: "同一份探测结果，1080p 蓝光 Remux 一整集（1006 个镜头，目标 95）：旧的平滑（差上限 4，会把镜头往上推）体积反而大 0.5%，最差 1% 镜头 VMAF 87.74 对 89.79，最差镜头 77.00 对 85.84，低于目标 2 分以上的帧 15.1% 对 10.0%。它从被抬高的镜头省下 550MB，又在本来就达标的镜头上多花了 583MB。现在的平滑只往下压，不会让任何镜头低于目标；按 261 个生产作业重放，差上限 8 会压低 28% 帧的 CRF、平均 6.5。" }),
    F("max_crf_delta", "相邻镜头 CRF 差上限", "平滑开启时生效。", { step: 0.5, min: 0 }),
    F("fractional_crf", "小数 CRF", "把插值出来的小数 CRF 传给 SVT-AV1。", { type: "bool" }),
  ]},
  { id: "grp-score", name: "打分", note: "用什么模型、在什么分辨率上比较探测编码和源", fields: [
    F("vmaf_model", "VMAF 模型", "1080p 模型的路径。", { type: "text", wide: true }),
    F("vmaf_model_4k", "4K 模型", "源宽度达到下面的阈值时改用它，并按原生分辨率打分。", { type: "text", wide: true }),
    F("vmaf_4k_min_width", "用 4K 模型的宽度", "低于此宽度用 1080p 模型。", { min: 0, max: 7680, unit: "px" }),
    F("vmaf_width", "送入 VMAF 的宽度", "只缩不放；0 = 原分辨率。只在用 1080p 模型时生效。", { min: 0, max: 7680, unit: "px" }),
    F("vmaf_threads", "VMAF 线程", "0 = 自动。写死 40 实测比自动慢 30%、内存翻倍。", {
      min: 0,
      summary: "展开：探测与校验的两条自动规则",
      note: "0 = 自动：探测按每个 worker 分到的核，校验按核数一半。显式值会两边都用，实测 4K 上 40 比自动慢 30%、内存翻倍。" }),
    F("ssimulacra2_model", "SSIMULACRA2 模型", "SSIMULACRA2 现在经 vszip 插件打分，不读这个键；只为兼容旧配置保留。", { type: "text", wide: true }),
    F("ssimulacra2_frame_step", "SSIMULACRA2 抽帧", "打分侧每 n 帧取 1；逐帧度量抽帧成立，和探测抽帧不同。", { min: 1, max: 60 }),
  ]},
  { id: "grp-res", name: "并发与内存", note: "0 都是按容器的 cgroup 预算自动算", fields: [
    F("probe_workers", "并行探测数", "0 = 按内存自动。", { min: 0, max: 256 }),
    F("encode_workers", "并行正式编码数", "0 = 按内存自动；每个 4K 实例持有几 GB 帧池。", { min: 0, max: 128 }),
    F("encode_threads", "每个编码实例的核数", "0（推荐）= 不钉核；只有容器不许碰没分给它的核时才设。", { min: 0, max: 512 }),
    F("probe_shared_reads", "合并读取参考", "同一镜头同时定下来的几次探测共用一次参考读取、在一个进程里打分。分数不变，失败就逐个重打。", { type: "bool" }),
    F("probe_cpu_charge", "探测的 CPU 计费", "探测按 lp 的几成计入 CPU 预算，1.0 = 满额；调低放更多并发，代价是余量。", { step: 0.05, min: 0.1, max: 1 }),
  ]},
  { id: "grp-subs", name: "字幕", note: "最后一步把源的音轨/字幕复用进输出时，对字幕做的三件事", fields: [
    F("drop_empty_subtitles", "丢掉空字幕轨", "默认开。只丢一条字幕都没有的轨；读不准一律保留。", {
      type: "bool",
      summary: "展开：Plex 烧空轨那次事故与判定方法",
      note: "源里一条字幕都没有的轨不再复制进输出。起因：Plex 自动选中了一条空的 PGS 轨并烧进画面——整集重编码、0.2-0.9 倍速、转码进程 660% CPU，而那条轨里什么都没有；成品库里 42/45 个输出的字幕轨全是空的。判定只读文件头：mkv 看 NUMBER_OF_FRAMES 统计 tag，没有 tag 就用 mkvmerge -J 的 num_index_entries（v74 不报这个属性，遇到就全保留并打日志），mp4 看轨道自己的时长 duration_ts（nb_frames 用不了：ffprobe 只在非零时才打印它，mov 还会给空轨补一个 padding sample，实测空轨读出来是 1）；读不到、读不懂、两个工具对不上一律保留——丢错一条就是毁掉那份字幕的唯一副本。" }),
    F("ass_srt_companion", "ASS 旁挂 srt", "默认开。ASS 轨原样保留，旁边多挂一条约 35KB 的纯文本 srt。", {
      type: "bool",
      summary: "展开：为什么特效字幕转出来一定是坏的",
      note: "每条保留下来的 ASS/SSA 字幕旁边再加一条纯文本 srt，ASS 轨本身原样保留、绝不转换。它搭在本来就要跑的那次 demux 上，每条约 35KB，给不渲染 ASS、只会烧字幕的播放器一个软字幕选择。ffmpeg 转出的 <font> 标签和字面的 {\\anN} 会被清掉；\\pos/\\move 是编码器自己丢的，所以特效/排版字幕转出来一定是坏的——这正是 ASS 必须留着的原因。" }),
    F("pgs_ocr_srt", "图形字幕 OCR 成 srt", "默认开。只做英文，图形轨原样保留，失败只降级不报错。", {
      type: "bool",
      summary: "展开实测数据（5005 条轨，字符错误率 0.1276%）",
      note: "把源里每条英文 PGS 图形字幕 OCR 成一条纯文本 srt 挂在旁边，图形轨本身原样保留、绝不删除。这是「丢掉空字幕轨」那个毛病的另一半：Plex 对图形字幕没有软字幕目标格式，选中了就只能烧进画面、整集重编码(0.2-0.9 倍速、转码进程约 660% CPU)；丢空轨只是让它不再选中空的，这一条是给真有内容的轨准备一份它能直接发出去的文本。生成的 srt 会接过 default 标记、原图形轨改写成非 default，否则 Plex 照样自动选图形轨，等于白做。只做英文，而且这是能力上限不是偏好：镜像里只装了 eng 一个 tesseract 模型，其它文字喂进去不会报错、只会吐出像模像样的乱码然后被当成字幕写进成品。成品库实测 5005 条图形轨里 1034 条是英文(语言 tag 全部写作 eng)，其中 929 条是 PGS、105 条是 DVD VobSub；VobSub 不是这里能读的格式，同样原样不动。准确度实测(用文件自带的 SDH 文本轨当基准，S.H.I.E.L.D. S05E05 共 711 条)：忽略大小写的字符错误率 0.1276%，689/711 条完全一致；真实库里跑的 71 个文件中 70 个通过结构门限。提取是挂在本来就要跑的那次 demux 上多一个输出，不额外读一遍源；没装 tesseract、解析不了、某条卡住、门限没过，一律降级成「这条轨没有 srt」并打告警，绝不会让编码失败。" }),
  ]},
  { id: "grp-verify", name: "校验与调试", note: "编码完成后抽几个镜头重新打分，对账探测预测和实际交付", fields: [
    F("verify_shots", "抽验镜头数", "0 = 关闭。这是全流程唯一的对账机制。", { min: 0 }),
    F("keep_probes", "保留探测文件", "调试用。", { type: "bool" }),
    F("probe_dataset", "记录探测数据集", "默认开。一集约 160 行，不记录就永久损失。", {
      type: "bool",
      summary: "展开：这些数据用来改进哪条映射线",
      note: "每探测完一个镜头往 <logs>/probe_dataset.jsonl 追加一行：镜头几何、探到的 (crf, 分数) 点、(q, 分数) 点、两个交点、最终 CRF。一集约 160 行。QSV→SVT 那条映射线的残差是关系本身而不是估计误差（104 对样本时已在渐近值 0.5% 以内），要改善只能靠更丰富的模型，而那需要跨集累积数据——不记录就永久损失。" }),
  ]},
];

// Exactly what PUT /api/settings/gpu writes (_GPU_KEYS in app/api.py), plus
// vulkan_device, which that endpoint takes separately because it lives in
// transcode.dovi rather than in the optimizer block. Anything else rendered
// here would be a control that reports success and saves nothing.
const GPU_FIELDS = [
  F("vmaf_sycl_device", "VMAF 打分设备", "用 libvmaf 的 SYCL 后端在 GPU 上打分。关闭 = CPU。作业开始时会先自检一次，设备不可用则整个作业退回 CPU。", { type: "sycl" }),
  F("vmaf_sycl_min_width", "GPU 打分的最小宽度", "源窄于此仍用 CPU。1080p 实测：零拷贝打分让探测阶段快一半、CPU 省七成；1920 以下没测过。", { min: 0, max: 7680, unit: "px" }),
  F("scenedetect_hwaccel", "分镜解码", "auto = 有显卡就用 VA-API 解码并缩放分镜那一趟；off = 一律软解。", { type: "select", options: [["auto", "auto：有显卡就用"], ["off", "off：一律软解"]] }),
  F("gpu_vram_budget_mb", "显存预算 (MB)", "0 = 自动（6000）：给 12GB 的卡留一半，因为看不见 Plex 占的那份。", {
    min: 0, max: 65536,
    summary: "展开：DRM fdinfo 看不到 Plex 那份",
    note: "本作业最多占用显卡多少显存，0 = 自动（6000）。worker 数管并发个数，这个管字节数——显卡耗尽的是后者。占用量用 DRM fdinfo 实测，但只看得见本容器的进程，Plex 的那份看不到，所以默认给 12GB 的卡留了一半。" }),
  F("gpu_watch", "GPU 监测进程", "单独一个进程盯着显卡（显存读数、内核日志、每隔几分钟一次小测试）。它报错或卡住时，所有 GPU 调用改走 CPU，grain_auto 等显卡恢复。", {
    type: "bool",
    summary: "展开：10-16 显存读数卡死在驱动里，任务停了 10 小时",
    note: "2026-10-16：B580 的 GT 重置之后，主进程读显存占用（DRM fdinfo）卡在 xe 驱动里，那个线程被内核杀掉，探测调度一直等它，暗黑 S02E08 停在 99.9% 十个小时。现在这类读数只在监测进程里做：它卡住了，主进程只是看到心跳停了，判定显卡不可用，打分、硬解、显卡探测全部改走 CPU；grain_auto 的降噪等显卡恢复（测试通过）再继续。" }),
  F("gpu_watch_kernel_log", "内核日志路径", "宿主机 kern.log 在容器里的路径（挂载 /var/log 只读）。留空 = 不看内核日志，只靠心跳和定期测试。", { type: "text", wide: true }),
  F("gpu_watch_test_s", "测试间隔", "监测进程多久做一次小测试（3 帧 VA-API 编码 + 一次 SYCL 打分）。出错后每分钟重测一次，直到通过。", { min: 60, max: 86400, unit: "s" }),
  F("vmaf_sycl_workers", "GPU 打分并发上限", "0 = 自动（6）。再加也没用，实测吞吐 4 个就到顶。", {
    min: 0, max: 32,
    summary: "展开：10 个 SYCL 上下文曾弄坏 B580",
    note: "同时最多几个探测在 GPU 上打分，0 = 自动（6）。显卡只有一块显存：各 10 个 SYCL 上下文 + VA-API 解码会话曾把 B580 撑爆并弄坏设备。加宽也没用，实测吞吐 4 个就到顶。" }),
  F("vmaf_zero_copy", "零拷贝打分", "默认 off。开了每次打分 23 → 1.4 CPU 秒，代价是约 1.55GB 显存。", {
    type: "select", options: [["auto", "auto：预检通过就用"], ["off", "off：常规读取"]],
    summary: "展开实测数据（B580 4K，247 次打分）",
    note: "探测打分时源窗口和探测文件两路都在 GPU（VA-API）上解码，帧直接交给 libvmaf 的 SYCL 后端，不回传内存。B580 4K 实测：常规每次打分 5.4s / 23 CPU 秒，零拷贝 1.18s / 1.36 CPU 秒，247 次打分逐帧分数完全一致；代价是每次打分约 1.55GB 显存，并发上限由显存决定。需要 SYCL 打分、4K 模型、源位深与探测编码一致；每个作业先两种方式各打一个窗口，不一致整个作业走常规读取，单个窗口失败退回常规打分。镜像需带 libva 的 libvmaf 和配套 ffmpeg 补丁。" }),
  F("reference_hwaccel", "打分参考解码", "默认 off：40 核上它反而更慢，只有 CPU 是瓶颈的机器才值得开。", {
    type: "select", options: [["auto", "auto：有 QSV 就用"], ["off", "off：一律软解"]],
    summary: "展开实测数据与 QSV 定位陷阱",
    note: "探测打分和验证时读源片的那一路是否用 GPU（VA-API）解码。默认 off：40 核实测它反而更慢（探测 401s→448s），只有 CPU 是瓶颈的机器才值得开（20 核上 826s→592s）。auto = 作业开始先各解 8 帧（带定位）做软解/硬解逐帧对比，不一致整个作业软解。用 VA-API 不用 QSV：QSV 解码器定位后保留的帧在部分源上和软解不同（像素一致、帧全错），VA-API 只给 ffmpeg 自带解码器加速，选帧和软解一样。只放这一路上 GPU：4K 帧回传 CPU 约 130 帧/秒封顶，探测池本来就吃到这个量。实测每次打分省 44% CPU、墙钟 -12%，分数不变。" }),
  F("vulkan_device", "Dolby Vision P5 转换设备", "libplacebo 应用 RPU 用的 Vulkan 设备，ffmpeg 的 -init_hw_device 选择器：序号或名字片段。空 = 让 ffmpeg 挑，有 GPU 就用 GPU；写 llvmpipe 强制软件渲染。", { type: "vulkan", wide: true }),
];

// The encode preset editor: one entry per VideoParams field the form writes,
// in the order the editor shows them. The preset name is not here - it is the
// record's identity, not one of its parameters.
const PRESET_FIELDS = [
  F("engine", "引擎", "", { type: "select", options: [["av1an", "av1an（串行探测）"], ["optimizer", "optimizer（分镜并行探测）"]] }),
  F("target_metric", "质量指标", "只对 optimizer 引擎生效。", { type: "select", options: [["vmaf", "VMAF"], ["ssimulacra2", "SSIMULACRA2（慢约 9 倍，目标值需重定标）"], ["xpsnr", "XPSNR（dB，约 42 ≈ 视觉无损）"]] }),
  F("target_quality", "目标质量", "分场景目标，如 75-85；留空 = 固定 CRF。", { type: "text", placeholder: "94-95" }),
  F("crf", "CRF", "越低越清晰、越慢；有目标质量时只作兜底。", { min: 0, max: 63, dflt: 28 }),
  F("preset", "SVT-AV1 速度", "0 最慢最好，13 最快。", { min: 0, max: 13, dflt: 4 }),
  // 降噪方式 is the editor's own control, not a VideoParams field (virtual): it is
  // read from grain_auto / film_grain when a preset opens and written back to
  // them on save, the one not chosen cleared - so a preset can never have both,
  // and the fields that belong to a method (only:) show only under it.
  F("denoise", "降噪方式", "自动降噪流程 = 我们的 GPU 降噪模型 + 实测颗粒写回；SVT 自带 = 编码器自己的颗粒合成。二选一，选了哪种下面才出现它的选项。", {
    type: "select", virtual: true,
    options: [["off", "关"], ["cnn", "自动降噪流程（GPU）"], ["svt", "SVT 自带颗粒合成"]],
    summary: "展开：两种方式的区别与盲测结果",
    note: "自动降噪流程：optimizer 引擎，需要 grain 降噪服务。先由降噪服务分析片源：噪点等级够高、颗粒是高斯型且逐帧新生成的胶片颗粒才开；干净片源、被编码器冻住或刻意做出来的颗粒质感一律不降噪，和降噪方式选「关」一样编码。开了之后：降噪（对齐前后各 3 帧的 v3 模型，去除量不超过这部片自己的颗粒强度），按降噪后的画面选 CRF，编码完再按镜头和亮度测出成片比原片少的颗粒，写进 AV1 的颗粒合成参数（不重新编码）。盲测 12 部剧（test-03 ~ test-09）全部胜出或持平，新片源码率比生产版少 33~44%。B580 上 4K 降噪约 9 fps，所以颗粒片源一集的总时间约翻倍。SVT 自带：编码器自己的胶片颗粒合成，固定强度，不先降噪，CRF 照原片选。两种方式只能选一种；选自动降噪流程时，额外参数里的 film-grain / film-grain-denoise / fgs-table 也会被忽略，作业日志写明忽略了什么。" }),
  F("grain_auto", "自动降噪流程", "由降噪方式决定。", { type: "bool", hidden: true }),
  F("grain_force", "跳过开关判定", "开 = 选了自动降噪流程就一定降噪，分析只用来定去除量；关 = 先由分析判断这集要不要降噪（干净、冻住或像刻意纹理的颗粒不降）。", { type: "bool", only: "cnn" }),
  F("grain_strength", "颗粒强度", "实测颗粒写回的比例：1 = 按实测，0.5 = 一半（默认）。", { step: 0.05, min: 0, max: 2, dflt: 0.5, only: "cnn" }),
  F("film_grain", "SVT 颗粒强度", "1-50，颗粒电影 8-10。", { min: 0, max: 50, dflt: 0, only: "svt" }),
  F("film_grain_denoise", "SVT 编码前去噪", "SVT 合成颗粒前先对源去噪。", { type: "bool", only: "svt" }),
  F("luminance_qp_bias", "暗帧 QP 偏置", "0 关。实测 50：体积 +9~10%，够不到目标的镜头 6/23 → 2/23。", {
    min: 0, max: 100, dflt: 0,
    summary: "展开实测数据（偏置 50，23 个镜头）",
    note: "0 关。按帧平均亮度降 QP，给暗帧更多比特。实测 50：体积 +9~10%，交付中位 +0.06~0.37 分，够不到目标的镜头 6/23 → 2/23。亮场也会涨，不只作用于暗帧。" }),
  F("passes", "编码遍数", "", { min: 1, max: 2, dflt: 1 }),
  F("keyint", "关键帧间隔", "", { min: 0, dflt: 240, unit: "帧" }),
  F("extra_split_sec", "长场景再切分", "", { min: 0, dflt: 60, unit: "秒" }),
  F("min_scene_len", "最小场景长度", "", { min: 0, dflt: 24, unit: "帧" }),
  F("tune", "tune", "0 = VQ，1 = PSNR，2 = SSIM。", { min: 0, max: 2, dflt: 0 }),
  F("pixel_format", "像素格式", "", { type: "select", options: [["yuv420p10le", "yuv420p10le"], ["yuv420p8le", "yuv420p8le"], ["yuv420p12le", "yuv420p12le"]] }),
  F("probes", "探测次数上限", "av1an 引擎；0 = 默认 4。", { min: 0, max: 10, dflt: 0 }),
  F("probing_rate", "探测抽帧", "每隔 n 帧探测一帧；0 = 用优化器设置。", { min: 0, max: 4, dflt: 0 }),
  F("probe_res", "探测分辨率", "av1an 引擎。", { type: "text", placeholder: "960x540" }),
  F("probing_vmaf_features", "VMAF 特征", "只对 av1an 引擎生效，optimizer 忽略。", { type: "text", placeholder: "default motionless" }),
  F("vmaf_threads", "VMAF 线程", "0 = 自动。写了会盖过优化器设置里的值，包括校验阶段。", { min: 0, dflt: 0 }),
  F("probe_video_params", "探测编码参数", "copy = 与正式编码相同。", { type: "text", placeholder: "preset=10", wide: true }),
  F("additional_video_params", "SVT-AV1 额外参数", "", { type: "text", placeholder: "--sharpness 1 --enable-qm 1", wide: true }),
];

// Which preset keys go to the server as integers. film_grain_denoise, grain_auto
// and grain_force are the booleans; everything else is sent as the trimmed
// string it was typed as.
const PRESET_INT = new Set(["crf", "preset", "film_grain", "luminance_qp_bias", "passes", "keyint", "extra_split_sec", "min_scene_len", "tune", "probes", "probing_rate", "vmaf_threads"]);

// The settings page's sections in page order: the desktop rail and the phone
// index grid are both generated from this, so neither can drift from the page.
// The optimizer's sub-entries are read out of OPT_GROUPS rather than repeated
// here - a hand-written rail beside a generated form is what let grp-subs be
// unreachable on phones for months. count marks the two sections that show a
// "how many differ from config.yaml" badge; the number itself is counted off
// the rendered fields, never off a second hard-coded key list.
const SECTIONS = [
  { id: "sec-key", name: "API 密钥" },
  { id: "sec-workers", name: "并行处理" },
  { id: "sec-gpu", name: "GPU", count: true },
  { id: "sec-opt", name: "优化器引擎", count: true,
    subs: OPT_GROUPS.map(g => ({ id: g.id, name: g.name })) },
  { id: "sec-safety", name: "源文件处理" },
  { id: "sec-presets", name: "编码预设" },
];
