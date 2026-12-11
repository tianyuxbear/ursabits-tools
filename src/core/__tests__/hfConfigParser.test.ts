import { describe, expect, it } from "vitest";
import { HfParseError, parseHfConfigJson } from "../hfConfigParser";

describe("parseHfConfigJson (robustness, hybrid detection & MoE bounds)", () => {
  it("parses DeepSeek-style MLA + MoE config.json and tags imported spec as preview", () => {
    const cfg = JSON.stringify({
      architectures: ["DeepseekV3ForCausalLM"],
      num_hidden_layers: 61,
      hidden_size: 7168,
      num_attention_heads: 128,
      kv_lora_rank: 512,
      qk_rope_head_dim: 64,
      qk_nope_head_dim: 128,
      v_head_dim: 128,
      n_routed_experts: 256,
      num_experts_per_tok: 8,
      n_shared_experts: 1,
      moe_intermediate_size: 2048,
      intermediate_size: 18432,
      first_k_dense_replace: 3,
      vocab_size: 129280,
      max_position_embeddings: 163840,
    });
    const { spec, warnings } = parseHfConfigJson(cfg);
    expect(spec.attentionType).toBe("mla");
    expect(spec.specStatus).toBe("preview");
    expect(spec.kvLoraRank).toBe(512);
    expect(spec.qkRopeHeadDim).toBe(64);
    expect(spec.qkNopeHeadDim).toBe(128);
    expect(spec.vHeadDim).toBe(128);
    expect(spec.isMoe).toBe(true);
    expect(spec.totalExperts).toBe(256);
    expect(spec.activeExperts).toBe(8);
    expect(spec.totalParamsB).toBeGreaterThan(640);
    expect(spec.totalParamsB).toBeLessThan(700);
    expect(warnings.length).toBeGreaterThan(0);
  });

  it("unwraps multimodal text_config and preserves Gemma-4 asymmetric fields", () => {
    const cfg = JSON.stringify({
      model_type: "gemma4",
      text_config: {
        num_hidden_layers: 60,
        hidden_size: 5376,
        num_attention_heads: 32,
        num_key_value_heads: 16,
        head_dim: 256,
        global_head_dim: 512,
        num_global_key_value_heads: 4,
        attention_k_eq_v: true,
        sliding_window: 1024,
        sliding_window_pattern: 6,
      },
    });
    const { spec } = parseHfConfigJson(cfg);
    expect(spec.attentionType).toBe("hybrid-swa");
    expect(spec.fullAttentionLayers).toBe(10);
    expect(spec.slidingWindowLayers).toBe(50);
    expect(spec.globalHeadDim).toBe(512);
    expect(spec.globalNumKvHeads).toBe(4);
    expect(spec.attentionKEqV).toBe(true);
  });

  it("inspects layer_types safely before linear_num_key_heads (handles null entries, linear/mamba & pure SWA)", () => {
    // Hybrid linear with explicit layer_types (36 linear + 12 full) AND non-string items ignored safely
    const gdn = JSON.stringify({
      num_hidden_layers: 48,
      hidden_size: 2048,
      num_attention_heads: 16,
      num_key_value_heads: 2,
      head_dim: 256,
      linear_num_key_heads: 16,
      linear_num_value_heads: 32,
      linear_key_head_dim: 128,
      linear_value_head_dim: 128,
      linear_conv_kernel_dim: 4,
      layer_types: [
        ...Array(36).fill("linear_attention"),
        ...Array(11).fill("full_attention"),
        null,
      ],
    });
    const { spec: gdnSpec } = parseHfConfigJson(gdn);
    expect(gdnSpec.attentionType).toBe("hybrid-linear");
    expect(gdnSpec.linearAttentionLayers).toBe(36);
    expect(gdnSpec.fullAttentionLayers).toBe(12);
    expect(gdnSpec.linearNumHeads).toBe(32);
    expect(gdnSpec.linearStateElementsPerLayer).toBe(32 * 128 * 128);
    expect(gdnSpec.linearConvElemsPerLayer).toBe(3 * (16 * 128 * 2 + 32 * 128));

    // Pure SWA (all layers sliding_attention)
    const pureSwa = JSON.stringify({
      num_hidden_layers: 32,
      hidden_size: 4096,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      sliding_window: 4096,
      layer_types: Array(32).fill("sliding_attention"),
    });
    const { spec: swaSpec } = parseHfConfigJson(pureSwa);
    expect(swaSpec.attentionType).toBe("hybrid-swa");
    expect(swaSpec.slidingWindowLayers).toBe(32);
    expect(swaSpec.fullAttentionLayers).toBe(0);
  });

  it("prevents string-number concatenation, maps AWQ 4-bit to int4, and clamps MoE bounds", () => {
    // String numbers must coerce numerically, NOT concatenate ("128" + 64 !== "12864")
    const strNums = JSON.stringify({
      num_hidden_layers: "61",
      hidden_size: "7168",
      num_attention_heads: "128",
      kv_lora_rank: "512",
      qk_nope_head_dim: "128",
      qk_rope_head_dim: "64",
      v_head_dim: "128",
      quantization_config: { quant_method: "awq", bits: 4 },
    });
    const { spec } = parseHfConfigJson(strNums);
    expect(spec.nativePrecision).toBe("int4");
    expect(spec.totalParamsB).toBeLessThan(100); // would blow up to >1000B if string-concatenated!

    // MoE bounds: first_k_dense_replace >= numLayers disables MoE; activeExperts > totalExperts clamped
    const allDenseReplace = JSON.stringify({
      num_hidden_layers: 12,
      hidden_size: 1024,
      num_attention_heads: 8,
      n_routed_experts: 8,
      num_experts_per_tok: 16,
      first_k_dense_replace: 12,
      tie_word_embeddings: true,
    });
    const { spec: denseSpec } = parseHfConfigJson(allDenseReplace);
    expect(denseSpec.isMoe).toBe(false);

    const clampedActive = JSON.stringify({
      num_hidden_layers: 12,
      hidden_size: 1024,
      num_attention_heads: 8,
      n_routed_experts: 8,
      num_experts_per_tok: 16,
      shared_expert_intermediate_size: 2048,
      quantization_config: { quant_method: "mxfp4" },
    });
    const { spec: moeSpec } = parseHfConfigJson(clampedActive);
    expect(moeSpec.isMoe).toBe(true);
    expect(moeSpec.activeExperts).toBe(8);
    expect(moeSpec.activeParamsB).toBeLessThanOrEqual(moeSpec.totalParamsB);
    expect(moeSpec.nativePrecision).toBe("mxfp4");
  });

  it("rejects malformed JSON, null/array roots, non-positive required fields, out-of-bounds, and overflow with typed HfParseError codes", () => {
    const assertCode = (input: string, code: string) => {
      try {
        parseHfConfigJson(input);
        expect.unreachable(`Expected HfParseError(${code})`);
      } catch (err) {
        expect(err).toBeInstanceOf(HfParseError);
        expect((err as HfParseError).code).toBe(code);
      }
    };

    assertCode("{bad", "invalid_json");
    assertCode("null", "not_object");
    assertCode("[]", "not_object");
    assertCode(
      JSON.stringify({
        num_hidden_layers: -10,
        hidden_size: 4096,
        num_attention_heads: 32,
      }),
      "missing_fields"
    );
    assertCode(
      JSON.stringify({
        num_hidden_layers: 5000,
        hidden_size: 4096,
        num_attention_heads: 32,
      }),
      "out_of_bounds"
    );
    assertCode(
      JSON.stringify({
        num_hidden_layers: 32,
        hidden_size: 4096,
        num_attention_heads: 32,
        n_routed_experts: 8192,
      }),
      "out_of_bounds"
    );
    assertCode(
      JSON.stringify({
        num_hidden_layers: 2048,
        hidden_size: 131072,
        num_attention_heads: 128,
        intermediate_size: 1e308,
      }),
      "overflow"
    );
  });

  it("preserves qk_rope_head_dim=0 and explicit n_shared_experts=0, emits warningCodes, and generates collision-free IDs", () => {
    // NoPE MLA with qk_rope_head_dim: 0 must NOT coerce to 64
    const nopeMla = JSON.stringify({
      num_hidden_layers: 45,
      hidden_size: 4096,
      num_attention_heads: 64,
      kv_lora_rank: 512,
      qk_rope_head_dim: 0,
      qk_nope_head_dim: 256,
      v_head_dim: 256,
      index_topk: 2048,
      layer_types: [
        ...Array(34).fill("linear_attention"),
        ...Array(11).fill("full_attention"),
      ],
    });
    const parsedNope = parseHfConfigJson(nopeMla);
    expect(parsedNope.spec.attentionType).toBe("hybrid-mla-linear");
    expect(parsedNope.spec.qkRopeHeadDim).toBe(0);
    expect(parsedNope.spec.mlaLayers).toBe(11);
    expect(parsedNope.spec.linearAttentionLayers).toBe(34);
    expect(parsedNope.spec.dsaTopK).toBe(2048);
    expect(parsedNope.warningCodes).toContain("estimated_params");

    // Explicit n_shared_experts: 0 MUST override shared_expert_intermediate_size (no phantom shared expert!)
    const baseZeroShared = {
      num_hidden_layers: 48,
      hidden_size: 2048,
      num_attention_heads: 32,
      num_key_value_heads: 4,
      head_dim: 128,
      intermediate_size: 6144,
      moe_intermediate_size: 768,
      num_experts: 128,
      num_experts_per_tok: 8,
      n_shared_experts: 0,
    };
    const withSize = parseHfConfigJson(
      JSON.stringify({ ...baseZeroShared, shared_expert_intermediate_size: 3072 })
    );
    const withoutSize = parseHfConfigJson(JSON.stringify(baseZeroShared));
    expect(withSize.spec.sharedExperts).toBe(0);
    expect(withSize.spec.activeParamsB).toBe(withoutSize.spec.activeParamsB);

    // Collision-free IDs across consecutive same-ms parses
    expect(withSize.spec.id).not.toBe(withoutSize.spec.id);

    // Unrecognized layer_types triggers unrecognized_hybrid warningCode
    const weirdHybrid = parseHfConfigJson(
      JSON.stringify({
        num_hidden_layers: 8,
        hidden_size: 1024,
        num_attention_heads: 8,
        layer_types: ["hyena_block", "full_attention"],
      })
    );
    expect(weirdHybrid.warningCodes).toContain("unrecognized_hybrid");
  });

  it("covers linearKeyHeads fallback, pure sliding_window, MQA/MHA, kv_shared_layers, quant formats & hostile text_config", () => {
    const linFallback = parseHfConfigJson(
      JSON.stringify({
        num_hidden_layers: 40,
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        linear_num_key_heads: 16,
        linear_num_value_heads: 32,
        linear_conv_kernel_dim: 4,
        quantization_config: { quant_method: "nvfp4" },
      })
    );
    expect(linFallback.spec.attentionType).toBe("hybrid-linear");
    expect(linFallback.spec.nativePrecision).toBe("nvfp4");
    expect(linFallback.spec.linearConvElemsPerLayer).toBeGreaterThan(0);

    const pureSwa = parseHfConfigJson(
      JSON.stringify({
        num_hidden_layers: 32,
        hidden_size: 4096,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        sliding_window: 4096,
        num_kv_shared_layers: 8,
        quantization_config: { quant_method: "mxfp8" },
      })
    );
    expect(pureSwa.spec.attentionType).toBe("hybrid-swa");
    expect(pureSwa.spec.fullAttentionLayers).toBe(0);
    expect(pureSwa.spec.kvSharedLayers).toBe(8);
    expect(pureSwa.spec.nativePrecision).toBe("mxfp8");

    const mqa = parseHfConfigJson(
      JSON.stringify({
        num_hidden_layers: 16,
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 1,
        text_config: null,
        quantization_config: { quant_method: "fp8" },
      })
    );
    expect(mqa.spec.attentionType).toBe("mqa");
    expect(mqa.spec.nativePrecision).toBe("fp8");

    const mha = parseHfConfigJson(
      JSON.stringify({
        num_hidden_layers: 16,
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 16,
        text_config: [],
        quantization_config: { quant_method: "gptq", bits: 4 },
      })
    );
    expect(mha.spec.attentionType).toBe("mha");
    expect(mha.spec.nativePrecision).toBe("int4");
  });
});
