export type Locale = "en" | "zh";

export interface Dictionary {
  blogLink: string;
  shareLink: string;
  copied: string;
  header: {
    navLabel: string;
    switchLang: string;
    toggleTheme: string;
  };
  contextBar: {
    label: string;
    fits: string;
    oom: string;
  };
  tabs: {
    modelKv: string;
    gpus: string;
    bandwidth: string;
    roofline: string;
  };
  tabsShort: {
    modelKv: string;
    gpus: string;
    bandwidth: string;
    roofline: string;
  };
  common: {
    showMath: string;
    hideMath: string;
    source: string;
    notes: string;
    searchPlaceholder: string;
    custom: string;
    useInWorkbench: string;
    active: string;
    all: string;
    preview: string;
    cancel: string;
    close: string;
    action: string;
    diff: string;
    uni: string;
    eff: string;
  };
  modelKv: {
    title: string;
    subtitle: string;
    modelSection: string;
    importConfig: string;
    weightPrecision: string;
    kvPrecision: string;
    quantScaleOverhead: string;
    contextLength: string;
    batchSize: string;
    deploymentTarget: string;
    advanced: string;
    prefixReuse: string;
    pagedOverhead: string;
    parallelismLabel: string;
    tpMode: string;
    dpEpMode: string;
    statePrecisionLabel: string;
    offloadToggleLabel: string;
    offloadedHostNote: string;
    marginalPerTok: string;
    fixedStatePerSeq: string;
    precisionFallbackHint: string;
    customModelMissingBanner: string;
    clearCustomModels: string;
    importWarningsTitle: string;
    exceedsHbm: string;
    copyMarkdown: string;
    markdownCopied: string;
    maxContextWarning: string;
    tpExceedsHeadsWarning: string;
    kvQuantMetaNotes: {
      bf16: string | null;
      fp8: string | null;
      int8: string | null;
      int4: string | null;
    };
    importErrors: {
      invalid_json: string;
      not_object: string;
      missing_fields: string;
      out_of_bounds: string;
      overflow: string;
    };
    importWarnings: {
      estimated_params: string;
      unrecognized_hybrid: string;
    };
    seqsUnit: string;
    tokUnit: string;
    expertsUnit: string;
    totalUnit: string;
    activeUnit: string;
    linearUnit: string;
    denseBadge: string;
    replicatedTag: string;
    oneSeqPrefix: string;
    gibTotal: string;
    kvTotalTitle: string;
    kvPerGpu: string;
    kvPerToken: string;
    mlaReplicatedNote: string;
    weightsTitle: string;
    weightsPerGpu: string;
    activeParamsTitle: string;
    uniqueReadAtBatch: string;
    hbmFitTitle: string;
    fits: string;
    oom: string;
    maxConcurrentSeq: string;
    hbmBreakdown: string;
    weightsLabel: string;
    kvLabel: string;
    overheadLabel: string;
    freeLabel: string;
    moeSaturationTitle: string;
    moeSaturationDesc: string;
    openRoofline: string;
    importModalTitle: string;
    importModalDesc: string;
    loadSample: string;
    parseAndApply: string;
    modelNameOptional: string;
    kvFormula: string;
    moeFormula: string;
    pleNote: string;
  };
  gpus: {
    title: string;
    subtitle: string;
    tiers: {
      datacenter: string;
      workstation: string;
      all: string;
    };
    densePeak: string;
    sparse24: string;
    sparseNotice: string;
    clearCompare: string;
    compareAction: string;
    removeCompare: string;
    comparePresets: {
      label: string;
      blackwellRubinMi455x: string;
      h200H20B200: string;
      ascend910c950: string;
    };
    ridgePrecLabel: string;
    baseTag: string;
    ridgeLabel: string;
    domainLabel: string;
    opsPerByte: string;
    kbPerSm: string;
    columns: {
      gpu: string;
      memory: string;
      bf16: string;
      fp8: string;
      fp4: string;
      ridge: string;
      scaleUp: string;
      tdp: string;
    };
    diffTitle: string;
    diffMetrics: {
      memory: string;
      bandwidth: string;
      fp4: string;
      fp8: string;
      bf16: string;
      scaleUp: string;
    };
    details: {
      formats: string;
      cache: string;
      hostBus: string;
      scaleOutNic: string;
    };
  };
  bandwidth: {
    title: string;
    subtitle: string;
    tiers: {
      all: string;
      memory: string;
      scaleUp: string;
      pcie: string;
      scaleOut: string;
      storage: string;
    };
    unidirectional: string;
    bidirectional: string;
    nominal: string;
    effective: string;
    payloadTitle: string;
    payloadPresets: {
      modelWeights: string;
      batchKv: string;
      singleSeqKv: string;
      ckpt100: string;
      dataset1tb: string;
    };
    bwCol: string;
    latencyCol: string;
    interconnectTierCol: string;
    oneWayTransferCol: string;
    busFactorLabel: string;
    ranksOptionSuffix: string;
    epTopKLabel: string;
    epDispatchCombineLabel: string;
    epDeepEpDedupLabel: string;
    domainExceedWarning: string;
    maxDomain: string;
    totalRoutedExperts: string;
    activeGpuHighlightBadge: string;
    pinActiveHardware: string;
    logRulerNote: string;
    sharedNote: string;
    collectiveTitle: string;
    collectiveSubtitle: string;
    opLabel: string;
    ranksLabel: string;
    tensorSizeLabel: string;
    fabricLabel: string;
    wireBytesRank: string;
    busBw: string;
    algBw: string;
    commTime: string;
  };
  roofline: {
    title: string;
    subtitle: string;
    idealBound: string;
    practicalTarget: string;
    ridgePoint: string;
    memoryBound: string;
    computeBound: string;
    prefillLabel: string;
    decodeLabel: string;
    ttft: string;
    tpot: string;
    perUserSpeed: string;
    clusterThroughput: string;
    batchSweepTitle: string;
    offloadTitle: string;
    offloadSubtitle: string;
    recomputePrefill: string;
    fasterThanRecompute: string;
    slowerThanRecompute: string;
    fallbackWarning: string;
    batchSizeLabel: string;
    contextLenLabel: string;
    logLogScale: string;
    xAxisLabel: string;
    yAxisLabel: string;
    peakPrefix: string;
    gemmPeakPrefix: string;
    batchCol: string;
    aiCol: string;
    tpotCol: string;
    totalTokCol: string;
    regimeCol: string;
    computeTag: string;
    memoryTag: string;
    tpCommToggle: string;
    recomputeLineLabel: string;
    offloadTtfbNote: string;
    hostOffloadNote: string;
    attnCeilingLabel: string;
  };
  footer: {
    disclaimer: string;
  };
  modelPicker: {
    searchPlaceholder: string;
    allFamilies: string;
    attnFilters: {
      all: string;
      mlaCsa: string;
      hybridLinear: string;
      hybridSwa: string;
      gqaDense: string;
    };
    modelsUnit: string;
    emptyTitle: string;
    emptyHint: string;
    clearSearch: string;
    resetFilters: string;
    keyboardHint: string;
  };
}

export const LOCALES: Record<Locale, Dictionary> = {
  en: {
    blogLink: "Blog",
    shareLink: "Share",
    copied: "Copied",
    header: {
      navLabel: "Tools navigation",
      switchLang: "Switch language",
      toggleTheme: "Toggle theme",
    },
    contextBar: {
      label: "Context",
      fits: "HBM OK",
      oom: "OOM",
    },
    tabs: {
      modelKv: "1. Model & KV",
      gpus: "2. Hardware",
      bandwidth: "3. Bandwidth",
      roofline: "4. Roofline",
    },
    tabsShort: {
      modelKv: "1. Model",
      gpus: "2. GPU",
      bandwidth: "3. BW",
      roofline: "4. Roofline",
    },
    common: {
      showMath: "Show Formulas & Specs",
      hideMath: "Hide Formulas & Specs",
      source: "Spec source",
      notes: "Engineering notes",
      searchPlaceholder: "Search GPU, arch, HBM4...",
      custom: "Custom",
      useInWorkbench: "Use",
      active: "Selected",
      all: "All",
      preview: "Preview / Est.",
      cancel: "Cancel",
      close: "Close",
      action: "Action",
      diff: "Diff",
      uni: "uni",
      eff: "eff",
    },
    modelKv: {
      title: "Model Footprint & KV Cache",
      subtitle:
        "Calculate static weights (BF16 / MXFP8 / NVFP4 / MXFP4), active params, MoE decode weight traffic, and KV cache across CSA/HCA, MLA, CED, Hybrid KDA/GDN/Mamba, and SWA architectures.",
      modelSection: "Model Architecture",
      importConfig: "Import config.json",
      weightPrecision: "Weight Precision",
      kvPrecision: "KV Cache Precision",
      quantScaleOverhead: "Microscaling / scale metadata",
      contextLength: "Context Length (tokens)",
      batchSize: "Batch Size (concurrent seqs)",
      deploymentTarget: "Target Hardware Cluster",
      advanced: "Prefix reuse & PagedAttention",
      prefixReuse: "Shared Prefix Reuse",
      pagedOverhead: "Paged Block Overhead",
      parallelismLabel: "Parallelism Layout",
      tpMode: "Tensor Parallel (TP)",
      dpEpMode: "DP-Attn + EP",
      statePrecisionLabel: "Recurrent State Dtype",
      offloadToggleLabel: "Offload conditional memory to Host RAM",
      offloadedHostNote: "Offloaded to Host RAM",
      marginalPerTok: "Marginal/tok",
      fixedStatePerSeq: "Fixed state/seq",
      precisionFallbackHint:
        "Target hardware lacks native compute for this weight precision; Roofline compute falls back to",
      customModelMissingBanner:
        "Shared URL referenced a local custom model that is not stored in this browser; showing default model instead.",
      clearCustomModels: "Clear saved custom models",
      importWarningsTitle: "Import notes",
      exceedsHbm: "Exceeds HBM Capacity",
      copyMarkdown: "Copy Sizing Report (MD)",
      markdownCopied: "Report Copied",
      maxContextWarning:
        "Context length exceeds this model's documented max context window",
      tpExceedsHeadsWarning:
        "TP degree exceeds query head count — consider DP-Attn + EP or lower TP",
      kvQuantMetaNotes: {
        bf16: null,
        fp8: "Per-head/block FP8 scales add ~1–3% metadata overhead in practice.",
        int8: "Per-head/token INT8 scales add ~1–3% metadata overhead in practice.",
        int4: "Group-wise INT4 KV (g=32–128) adds ~6–25% scale/zero-point metadata in practice.",
      },
      importErrors: {
        invalid_json: "Invalid JSON syntax — check commas, quotes, and braces.",
        not_object: "Invalid config.json: root value must be a JSON object.",
        missing_fields:
          "Missing required positive fields: num_hidden_layers, hidden_size, or num_attention_heads.",
        out_of_bounds:
          "One or more architecture dimensions exceed supported bounds (layers <= 2048, hidden <= 131072, heads/experts <= 4096).",
        overflow:
          "Estimated parameter count overflowed finite bounds — check dimension values.",
      },
      importWarnings: {
        estimated_params:
          "Parameter counts are estimated from config.json dimensions and tagged as Preview.",
        unrecognized_hybrid:
          "Unrecognized hybrid layer pattern detected; defaulted attention layout may need manual review.",
      },
      seqsUnit: "seqs",
      tokUnit: "tok",
      expertsUnit: "experts",
      totalUnit: "total",
      activeUnit: "active",
      linearUnit: "linear",
      denseBadge: "DENSE",
      replicatedTag: "replicated",
      oneSeqPrefix: "1 seq",
      gibTotal: "GiB total",
      kvTotalTitle: "KV Cache (Batch Total)",
      kvPerGpu: "Per GPU",
      kvPerToken: "Per token",
      mlaReplicatedNote: "Compressed KV replicated across TP ranks",
      weightsTitle: "Model Weights (GPU Resident)",
      weightsPerGpu: "Per GPU (sharded)",
      activeParamsTitle: "Active / Token vs Decode Read",
      uniqueReadAtBatch: "Unique weights read",
      hbmFitTitle: "Cluster HBM Capacity",
      fits: "FITS IN HBM",
      oom: "EXCEEDS HBM",
      maxConcurrentSeq: "Max concurrent seqs",
      hbmBreakdown: "Per-GPU HBM Breakdown",
      weightsLabel: "Weights",
      kvLabel: "KV Cache",
      overheadLabel: "Activations / Runtime (~10%)",
      freeLabel: "Free KV Headroom",
      moeSaturationTitle: "MoE Decode Weight Traffic vs Batch Size",
      moeSaturationDesc:
        "Even with sparse per-token FLOPs, concurrent tokens touch distinct routed experts (coupon collector) — decode HBM reads rapidly converge toward total routed weights.",
      openRoofline: "Analyze on Roofline",
      importModalTitle: "Paste HuggingFace config.json",
      importModalDesc:
        "Auto-detects GQA/MHA/MQA, MLA, Hybrid GDN/Linear, Hybrid SWA, and MoE routing. Runs 100% locally in your browser.",
      loadSample: "Load DeepSeek-V3 sample",
      parseAndApply: "Parse & Apply",
      modelNameOptional: "Custom label (optional)",
      kvFormula: "KV Cache Formula",
      moeFormula: "MoE Expected Expert Traffic",
      pleNote: "Includes offloadable conditional memory",
    },
    gpus: {
      title: "AI Hardware & Accelerator Atlas",
      subtitle:
        "Strict Dense peak compute across BF16, FP8 (MXFP8), and FP4 (NVFP4 / MXFP4), with HBM bandwidth, Roofline ridge points, and scale-up domains.",
      tiers: {
        datacenter: "Data Center",
        workstation: "Workstation & Edge",
        all: "All",
      },
      densePeak: "Dense Peak",
      sparse24: "2:4 Sparsity / Adaptive",
      sparseNotice:
        "Default view strictly reports Dense peak TFLOPS/PFLOPS. Click any row to inspect low-precision formats, L2/SRAM, host bus, and paired NIC.",
      clearCompare: "Clear",
      compareAction: "Compare",
      removeCompare: "Remove",
      comparePresets: {
        label: "Quick Diff",
        blackwellRubinMi455x: "Blackwell vs Rubin vs MI455X",
        h200H20B200: "H200 vs H20-141G vs B200",
        ascend910c950: "Ascend 910C vs 950PR/DT",
      },
      ridgePrecLabel: "Ridge",
      baseTag: "BASE",
      ridgeLabel: "Ridge",
      domainLabel: "Domain",
      opsPerByte: "Ops/B",
      kbPerSm: "KB/SM",
      columns: {
        gpu: "Accelerator",
        memory: "Memory & BW",
        bf16: "BF16",
        fp8: "FP8",
        fp4: "FP4",
        ridge: "Ridge",
        scaleUp: "Scale-Up (Bi)",
        tdp: "TDP",
      },
      diffTitle: "Side-by-Side Comparison",
      diffMetrics: {
        memory: "Memory",
        bandwidth: "Memory BW",
        fp4: "FP4",
        fp8: "FP8",
        bf16: "BF16",
        scaleUp: "Scale-Up (Bi)",
      },
      details: {
        formats: "Low-Precision Formats",
        cache: "L2 / SRAM per SM",
        hostBus: "Host Interface",
        scaleOutNic: "Typical Scale-Out NIC",
      },
    },
    bandwidth: {
      title: "AI Cluster Bandwidth & Latency Hierarchy",
      subtitle:
        "Unified log-scale ladder from on-chip SRAM and HBM4 to NVLink 6 / UALink / UnifiedBus, PCIe 5–7, 1.6T IB/RoCE, and Gen5/Gen6 NVMe — with Uni/Bi & Goodput controls.",
      tiers: {
        all: "All Tiers",
        memory: "Memory & HBM",
        scaleUp: "Scale-Up",
        pcie: "PCIe & CXL",
        scaleOut: "Scale-Out Net",
        storage: "NVMe & Storage",
      },
      unidirectional: "Unidirectional",
      bidirectional: "Bidirectional",
      nominal: "Nominal Peak",
      effective: "Effective Goodput",
      payloadTitle: "Transfer Payload",
      payloadPresets: {
        modelWeights: "Model Weights",
        batchKv: "Batch KV",
        singleSeqKv: "1-Seq KV",
        ckpt100: "100 GB Ckpt",
        dataset1tb: "1 TB Dataset",
      },
      bwCol: "Bandwidth (log scale)",
      latencyCol: "Latency",
      interconnectTierCol: "Interconnect / Tier",
      oneWayTransferCol: "1-Way Time",
      busFactorLabel: "Bus Factor",
      ranksOptionSuffix: "ranks",
      epTopKLabel: "Top-k Experts",
      epDispatchCombineLabel: "Dispatch + Combine (2×)",
      epDeepEpDedupLabel: "DeepEP Node Dedup",
      domainExceedWarning: "Exceeds single scale-up domain — crosses scale-out fabric",
      maxDomain: "max",
      totalRoutedExperts: "Total Routed Experts",
      activeGpuHighlightBadge: "Active GPU",
      pinActiveHardware: "Pin Active GPU Tiers",
      logRulerNote: "Decades: 1 · 10 · 100 · 1K · 10K GB/s",
      sharedNote: "Shared bus (not doubled)",
      collectiveTitle: "Collective Communication Estimator",
      collectiveSubtitle:
        "First-principles NCCL/HCCL bandwidth + latency (α + M/BW) lower bounds distinguishing busbw vs algbw for TP AllReduce, EP All-to-All, and FSDP AllGather / ReduceScatter.",
      opLabel: "Collective Op",
      ranksLabel: "Ranks (N)",
      tensorSizeLabel: "Tensor Size M (MB)",
      fabricLabel: "Interconnect",
      wireBytesRank: "Wire Traffic / Rank",
      busBw: "Effective BusBW",
      algBw: "Effective AlgBW",
      commTime: "Est. Comm Time",
    },
    roofline: {
      title: "LLM Inference Roofline & KV Offload Breakeven",
      subtitle:
        "Plot Prefill and Decode arithmetic intensity against your selected cluster's HBM slope and BF16/FP8/FP4 Tensor Core ceiling.",
      idealBound: "100% Ideal Bound",
      practicalTarget: "Practical (65% MFU / 82% HBM)",
      ridgePoint: "Ridge Point",
      memoryBound: "MEMORY-BOUND",
      computeBound: "COMPUTE-BOUND",
      prefillLabel: "Prefill",
      decodeLabel: "Decode",
      ttft: "TTFT Lower Bound",
      tpot: "TPOT Lower Bound",
      perUserSpeed: "Per-User Decode",
      clusterThroughput: "Cluster Throughput",
      batchSweepTitle: "Decode Batch Scaling (B = 1 → 512)",
      offloadTitle: "Prefix KV Offload vs Prefill Recompute (1 Sequence)",
      offloadSubtitle:
        "Compare loading 1 sequence's per-GPU KV cache over C2C, PCIe, RDMA, or NVMe (including TTFB latency) against recomputing Prefill on this cluster.",
      recomputePrefill: "Prefill Recompute Baseline",
      fasterThanRecompute: "faster",
      slowerThanRecompute: "slower",
      fallbackWarning:
        "Selected hardware lacks native compute for this precision; Tensor Core peak falls back to",
      batchSizeLabel: "Batch Size (B)",
      contextLenLabel: "Prompt / Context Length (S)",
      logLogScale: "Log-Log Scale",
      xAxisLabel: "Arithmetic Intensity (FLOPs / Byte)",
      yAxisLabel: "Attainable Compute",
      peakPrefix: "Peak",
      gemmPeakPrefix: "GEMM Peak",
      batchCol: "Batch",
      aiCol: "AI (Ops/B)",
      tpotCol: "TPOT",
      totalTokCol: "Total tok/s",
      regimeCol: "Regime",
      computeTag: "COMPUTE",
      memoryTag: "MEMORY",
      tpCommToggle: "+ TP AllReduce Floor",
      recomputeLineLabel: "Recompute",
      offloadTtfbNote: "Per-GPU KV + wire/storage TTFB",
      hostOffloadNote:
        "Conditional memory offloaded to Host DRAM — decode prefetches sparse lookups over PCIe / C2C",
      attnCeilingLabel: "Attn Peak",
    },
    footer: {
      disclaimer:
        "First-principles MLSys estimates · Verified against official datasheets & HuggingFace configs",
    },
    modelPicker: {
      searchPlaceholder: "Search model, lab, MLA, 35B, 2026...",
      allFamilies: "All Labs",
      attnFilters: {
        all: "All Attn",
        mlaCsa: "MLA / CSA",
        hybridLinear: "Hybrid Linear",
        hybridSwa: "Hybrid SWA",
        gqaDense: "GQA / Dense",
      },
      modelsUnit: "models",
      emptyTitle: "No matching models",
      emptyHint: "Try another keyword or reset active filters.",
      clearSearch: "Clear search",
      resetFilters: "Reset filters",
      keyboardHint: "↑↓ navigate · ↵ select · Esc close",
    },
  },
  zh: {
    blogLink: "博客",
    shareLink: "分享链接",
    copied: "已复制",
    header: {
      navLabel: "工具导航",
      switchLang: "切换语言",
      toggleTheme: "切换主题",
    },
    contextBar: {
      label: "当前上下文",
      fits: "显存充足",
      oom: "显存超限",
    },
    tabs: {
      modelKv: "1. 模型与 KV",
      gpus: "2. 硬件规格",
      bandwidth: "3. 带宽天梯",
      roofline: "4. Roofline",
    },
    tabsShort: {
      modelKv: "1. 模型",
      gpus: "2. 硬件",
      bandwidth: "3. 带宽",
      roofline: "4. Roofline",
    },
    common: {
      showMath: "展开公式与规格说明",
      hideMath: "收起公式与规格说明",
      source: "规格来源",
      notes: "工程备注",
      searchPlaceholder: "搜索型号、架构、HBM4、NVFP4...",
      custom: "自定义",
      useInWorkbench: "选用",
      active: "已选中",
      all: "全部",
      preview: "预览 / 估算",
      cancel: "取消",
      close: "关闭",
      action: "操作",
      diff: "对比",
      uni: "单向",
      eff: "有效",
    },
    modelKv: {
      title: "模型权重、激活参数与 KV Cache",
      subtitle:
        "测算 BF16 / MXFP8 / NVFP4 / MXFP4 静态权重、单 Token 激活参数、MoE 批访存膨胀，以及 CSA/HCA / MLA / CED / Hybrid KDA·GDN·Mamba / SWA 架构的 KV 占用。",
      modelSection: "模型架构",
      importConfig: "导入 config.json",
      weightPrecision: "权重精度",
      kvPrecision: "KV Cache 精度",
      quantScaleOverhead: "计入微缩 / 块级 Scale 开销",
      contextLength: "上下文长度 (tokens)",
      batchSize: "批大小 Batch Size (并发序列)",
      deploymentTarget: "部署硬件集群",
      advanced: "前缀复用与分页开销",
      prefixReuse: "共享前缀命中率",
      pagedOverhead: "分页碎片开销",
      parallelismLabel: "并行策略",
      tpMode: "张量并行 (TP)",
      dpEpMode: "DP-Attn + EP",
      statePrecisionLabel: "循环状态精度",
      offloadToggleLabel: "条件记忆表 Offload 至主机内存",
      offloadedHostNote: "已卸载至主机内存",
      marginalPerTok: "边际增量/tok",
      fixedStatePerSeq: "固定状态/序列",
      precisionFallbackHint:
        "当前硬件不支持该权重精度的原生算力，Roofline 算力将回退至",
      customModelMissingBanner:
        "分享链接指向的本地自定义模型未保存在此浏览器中，已自动切换为默认模型。",
      clearCustomModels: "清除已保存自定义模型",
      importWarningsTitle: "解析提示",
      exceedsHbm: "超出 HBM 显存上限",
      copyMarkdown: "复制测算报告 (MD)",
      markdownCopied: "报告已复制",
      maxContextWarning: "当前上下文长度超过该模型的标称最大上下文窗口",
      tpExceedsHeadsWarning:
        "TP 并行度超过 Query 注意力头数，建议切换为 DP-Attn + EP 或降低 TP",
      kvQuantMetaNotes: {
        bf16: null,
        fp8: "实际部署中每头 / 块级 FP8 Scale 约增加 1–3% 元数据开销。",
        int8: "实际部署中每头 / Token 级 INT8 Scale 约增加 1–3% 元数据开销。",
        int4: "分组 INT4 KV（g=32–128）实际约增加 6–25% Scale 与零点元数据开销。",
      },
      importErrors: {
        invalid_json: "JSON 语法错误，请检查括号、引号与逗号。",
        not_object: "无效的 config.json：根节点必须为 JSON 对象。",
        missing_fields:
          "缺少必需的正整数字段：num_hidden_layers、hidden_size 或 num_attention_heads。",
        out_of_bounds:
          "部分维度超出支持范围（层数 <= 2048，隐藏维 <= 131072，头数/专家数 <= 4096）。",
        overflow: "估算参数量溢出有效数值范围，请检查配置字段。",
      },
      importWarnings: {
        estimated_params: "参数量系基于 config.json 维度估算，已标记为预览 / 估算。",
        unrecognized_hybrid:
          "检测到未识别的混合层结构，默认注意力布局可能需要人工核对。",
      },
      seqsUnit: "并发",
      tokUnit: "tok",
      expertsUnit: "专家",
      totalUnit: "总计",
      activeUnit: "激活",
      linearUnit: "线性层",
      denseBadge: "稠密",
      replicatedTag: "冗余保存",
      oneSeqPrefix: "单序列",
      gibTotal: "GiB 总计",
      kvTotalTitle: "KV Cache（总批占用）",
      kvPerGpu: "单卡占用",
      kvPerToken: "单 Token 大小",
      mlaReplicatedNote: "压缩 KV 在 TP 间默认冗余保存",
      weightsTitle: "模型权重（驻留显存）",
      weightsPerGpu: "单卡权重分片",
      activeParamsTitle: "单 Token 激活 vs Decode 访存",
      uniqueReadAtBatch: "当前去重访存",
      hbmFitTitle: "集群 HBM 显存适配",
      fits: "显存可容纳",
      oom: "超出显存上限",
      maxConcurrentSeq: "理论最大并发序列",
      hbmBreakdown: "单卡 HBM 占用分解",
      weightsLabel: "权重",
      kvLabel: "KV Cache",
      overheadLabel: "激活与框架预留 (~10%)",
      freeLabel: "剩余 KV 空间",
      moeSaturationTitle: "MoE Decode 访存权重随 Batch 膨胀曲线",
      moeSaturationDesc:
        "单 Token 算力只看激活参数，但并发 Token 会命中不同专家（优惠券收集模型），Decode 阶段实际 HBM 读取量会快速向全量路由权重收敛。",
      openRoofline: "前往 Roofline 分析",
      importModalTitle: "粘贴 HuggingFace config.json",
      importModalDesc:
        "自动识别 GQA/MHA/MQA、MLA、Hybrid GDN/线性注意力、Hybrid SWA 与 MoE 路由，纯本地解析不上传。",
      loadSample: "填入 DeepSeek-V3 示例",
      parseAndApply: "解析并应用",
      modelNameOptional: "自定义名称（可选）",
      kvFormula: "KV Cache 计算公式",
      moeFormula: "MoE 期望命中专家与访存公式",
      pleNote: "含可 Offload 至主机内存的条件记忆参数",
    },
    gpus: {
      title: "AI 硬件与加速器规格全景",
      subtitle:
        "严格展示 BF16 / FP8 (MXFP8) / FP4 (NVFP4·MXFP4) 稠密峰值算力、HBM 带宽、Roofline 拐点与 Scale-Up 域规模。",
      tiers: {
        datacenter: "数据中心",
        workstation: "工作站与桌面",
        all: "全部",
      },
      densePeak: "Dense 稠密",
      sparse24: "2:4 稀疏 / 自适应",
      sparseNotice:
        "默认严格展示 Dense 稠密算力；点击任意一行可展开查看低精度微缩格式、L2/SRAM、主机总线与配套 NIC。",
      clearCompare: "清空",
      compareAction: "对比",
      removeCompare: "移除",
      comparePresets: {
        label: "快速对比",
        blackwellRubinMi455x: "Blackwell vs Rubin vs MI455X",
        h200H20B200: "H200 vs H20-141G vs B200",
        ascend910c950: "昇腾 910C vs 950PR/DT",
      },
      ridgePrecLabel: "拐点精度",
      baseTag: "基准",
      ridgeLabel: "拐点",
      domainLabel: "域规模",
      opsPerByte: "Ops/B",
      kbPerSm: "KB/SM",
      columns: {
        gpu: "加速器",
        memory: "显存与带宽",
        bf16: "BF16",
        fp8: "FP8",
        fp4: "FP4",
        ridge: "拐点",
        scaleUp: "Scale-Up (双向)",
        tdp: "TDP",
      },
      diffTitle: "多卡并排对比",
      diffMetrics: {
        memory: "显存容量",
        bandwidth: "显存带宽",
        fp4: "FP4",
        fp8: "FP8",
        bf16: "BF16",
        scaleUp: "Scale-Up (双向)",
      },
      details: {
        formats: "低精度微缩格式",
        cache: "L2 / 每 SM 共享内存",
        hostBus: "主机接口",
        scaleOutNic: "典型配套 Scale-Out NIC",
      },
    },
    bandwidth: {
      title: "AI 集群带宽与延迟天梯图",
      subtitle:
        "对数刻度贯通片上 SRAM / HBM4、NVLink 6 / UALink / UnifiedBus 2.0、PCIe 5–7、1.6T IB/RoCE 与 Gen5/Gen6 NVMe，支持单双向与理论/有效带宽切换。",
      tiers: {
        all: "全部层级",
        memory: "片上与显存",
        scaleUp: "Scale-Up 域内",
        pcie: "PCIe 与 CXL",
        scaleOut: "Scale-Out 网络",
        storage: "NVMe 与存储",
      },
      unidirectional: "单向",
      bidirectional: "双向",
      nominal: "理论标称",
      effective: "有效 Goodput",
      payloadTitle: "搬运数据量",
      payloadPresets: {
        modelWeights: "当前权重",
        batchKv: "当前 Batch KV",
        singleSeqKv: "单序列 KV",
        ckpt100: "100 GB 权重",
        dataset1tb: "1 TB 数据集",
      },
      bwCol: "带宽（对数刻度）",
      latencyCol: "典型延迟",
      interconnectTierCol: "互联总线 / 层级",
      oneWayTransferCol: "单向搬运耗时",
      busFactorLabel: "总线系数",
      ranksOptionSuffix: "卡",
      epTopKLabel: "Top-k 专家数",
      epDispatchCombineLabel: "Dispatch + Combine (2×)",
      epDeepEpDedupLabel: "DeepEP 节点去重",
      domainExceedWarning: "超出单 Scale-Up 域规模，将跨 Scale-Out 网络通信",
      maxDomain: "上限",
      totalRoutedExperts: "路由专家总数",
      activeGpuHighlightBadge: "当前芯片",
      pinActiveHardware: "置顶当前芯片链路",
      logRulerNote: "对数刻度：1 · 10 · 100 · 1K · 10K GB/s",
      sharedNote: "共享总线不翻倍",
      collectiveTitle: "集合通信（Collective Comm）速算器",
      collectiveSubtitle:
        "基于 NCCL/HCCL 带宽与延迟下界（α + M/BW，严格区分 busbw 与 algbw），估算 TP AllReduce、EP All-to-All、FSDP AllGather / ReduceScatter 耗时。",
      opLabel: "集合通信原语",
      ranksLabel: "参与卡数 (N)",
      tensorSizeLabel: "张量体积 M (MB)",
      fabricLabel: "互联链路",
      wireBytesRank: "单卡线缆发送量",
      busBw: "有效 BusBW",
      algBw: "有效 AlgBW",
      commTime: "预计通信耗时",
    },
    roofline: {
      title: "LLM 推理 Roofline 与 KV Offload 盈亏分析",
      subtitle:
        "将当前模型 + 硬件集群的 Prefill 与 Decode 算术强度实时投射到硬件 Roofline 上，识别算力/访存瓶颈并评估 KV Offload 收益。",
      idealBound: "100% 理想边界",
      practicalTarget: "工程参考 (65% MFU / 82% HBM)",
      ridgePoint: "算术强度拐点",
      memoryBound: "访存受限",
      computeBound: "算力受限",
      prefillLabel: "Prefill 阶段",
      decodeLabel: "Decode 阶段",
      ttft: "理论 TTFT 下界",
      tpot: "理论 TPOT 下界",
      perUserSpeed: "单路生成速度",
      clusterThroughput: "集群总吞吐上限",
      batchSweepTitle: "Decode 批大小扩展曲线 (B = 1 → 512)",
      offloadTitle: "Prefix KV 加载 vs Prefill 重算盈亏对比（单序列）",
      offloadSubtitle:
        "对比通过 C2C / PCIe / RDMA / NVMe（含首字节延迟）恢复单卡 KV Cache 与直接重算 Prefill 的耗时。",
      recomputePrefill: "Prefill 重算基线",
      fasterThanRecompute: "快于重算",
      slowerThanRecompute: "慢于重算",
      fallbackWarning:
        "当前硬件不支持该权重的原生低精度算力，Tensor Core 峰值自动回退至",
      batchSizeLabel: "批大小 Batch Size (B)",
      contextLenLabel: "提示词 / 上下文长度 (S)",
      logLogScale: "双对数坐标",
      xAxisLabel: "算术强度 Arithmetic Intensity (FLOPs / Byte)",
      yAxisLabel: "可达算力",
      peakPrefix: "峰值",
      gemmPeakPrefix: "线性峰值",
      batchCol: "Batch",
      aiCol: "AI (Ops/B)",
      tpotCol: "TPOT",
      totalTokCol: "集群吞吐 tok/s",
      regimeCol: "瓶颈区间",
      computeTag: "算力受限",
      memoryTag: "访存受限",
      tpCommToggle: "+ TP AllReduce 通信下界",
      recomputeLineLabel: "重算基线",
      offloadTtfbNote: "按单卡 KV + 链路/存储首字节延迟",
      hostOffloadNote:
        "条件记忆表已卸载至主机内存 — Decode 阶段经 PCIe / C2C 异步预取稀疏查表",
      attnCeilingLabel: "注意力峰值",
    },
    footer: {
      disclaimer: "第一性原理 MLSys 工程估算 · 参数核对自官方白皮书与 HuggingFace 配置",
    },
    modelPicker: {
      searchPlaceholder: "搜索模型名、厂商、MLA、35B、2026...",
      allFamilies: "全部厂商",
      attnFilters: {
        all: "全部注意力",
        mlaCsa: "MLA / CSA",
        hybridLinear: "线性混合",
        hybridSwa: "滑动窗口 SWA",
        gqaDense: "GQA / 稠密",
      },
      modelsUnit: "个模型",
      emptyTitle: "未找到匹配的模型",
      emptyHint: "请尝试其他关键词或重置筛选条件。",
      clearSearch: "清空搜索",
      resetFilters: "重置筛选",
      keyboardHint: "↑↓ 选择 · ↵ 确认 · Esc 关闭",
    },
  },
};
