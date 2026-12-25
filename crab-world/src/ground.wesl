// The ground's fragment (ground.rs): procedural detail over the terrain mesh's
// vertex biome tint, derived from the anchor-relative ground plane. Octaves are
// faded by their on-screen footprint (fwidth), so detail exists on foot and at
// landing height but never shimmers from the plane.

import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

import package::noise::{vnoise, footprint_fade};
import package::ground_detail::{fine_color, relief_normal};

// Global diffuse-albedo scale (rl#404: "reduce ground reflectance"). Modest by
// design; the moon-brightness knob is FULL_MOON_LUX (moon.rs), not this.
const GROUND_REFLECTANCE: f32 = 0.8;

// x: meso, y: grain, z: relief (GroundDetail::strengths, ground.rs).
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> strengths: vec4<f32>;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    let wp = in.world_position.xyz;
    // Anchor-relative (rl#334/rl#354): the terrain mesh's entity is translated by
    // −anchor, so this varying stays small — hence precise — near play.
    let p = in.world_position.xz;
    // The clamp is a degenerate-derivative guard only — it must sit BELOW any real
    // footprint, or it lies to the detail descents: at 1e-4 it capped fw over most
    // of an on-foot down-look (the player eye is centimeters up, so near ground is
    // 0.02-0.1 mm/px) and froze the descent's octave choice there (rl#390).
    let fw = max(max(fwidth(p.x), fwidth(p.y)), 1e-5);
    let fw_y = max(fwidth(wp.y), 1e-4);
    let base = pbr_input.material.base_color.rgb;
    let normal = normalize(in.world_normal);
    let weights = normal * normal;

    var rgb = base * vec3(0.65, 0.88, 1.32);

    // Meso mottling (tens of meters): the mid-range octave gap between biome bands
    // and on-foot detail.
    let meso_n = vnoise(p / 26.0, 21u) * footprint_fade(26.0, fw)
        + vnoise(p / 9.0, 22u) * 0.7 * footprint_fade(9.0, fw);
    // Echo the aurora down the slopes. Fade each ribbon before its edge aliases.
    let drift = vnoise(p / 1.4, 34u);
    let wave = abs(meso_n + 0.18 * drift);
    let ribbon = (1.0 - smoothstep(0.03, 0.28, wave)) * footprint_fade(1.4, fw);
    let violet = vec3(0.48, 0.09, 0.72);
    rgb = mix(rgb, violet, clamp(2.2 * ribbon * strengths.x, 0.0, 1.0));
    rgb *= 1.0 + 0.35 * strengths.x * meso_n;

    // Grass clumps: darker tufted patches where the biome tint is green.
    let veg = clamp((base.g - max(base.r, base.b)) * 6.0, 0.0, 1.0);
    let tuft = smoothstep(0.15, 0.75, drift) * veg * footprint_fade(1.4, fw);
    rgb *= 1.0 - 0.30 * strengths.y * tuft;

    // Horizontal detail stretches into streaks on steep slopes.
    let cliff = smoothstep(0.003, 0.065, 1.0 - normal.y);
    var grain = fine_color(p, fw, strengths.y);
    if cliff > 0.0 {
        let cliff_fw = max(fw, fw_y);
        let rock = dot(weights, vec3(vnoise(wp.zy / 1.7, 42u),
            vnoise(p / 1.7, 40u), vnoise(wp.xy / 1.7, 41u)));
        let chips = dot(weights, vec3(vnoise(wp.zy / 0.36, 44u),
            vnoise(p / 0.36, 45u), vnoise(wp.xy / 0.36, 43u)));
        let glint = smoothstep(0.32, 0.53, chips) * footprint_fade(0.36, cliff_fw);
        rgb += vec3(0.19, 0.23, 0.37) * cliff * glint;
        let seams = 1.0 - smoothstep(0.01, 0.15, abs(rock));
        rgb *= 1.0 + cliff * (0.52 * rock - 0.44 * seams) * footprint_fade(1.7, cliff_fw);
        grain = dot(weights, vec3(fine_color(wp.zy, cliff_fw, strengths.y),
            grain, fine_color(wp.xy, cliff_fw, strengths.y)));
    }

    // max(): the octave stack's extreme negative tail can sum past -1, and a
    // negative multiplier inverts color under lighting — floor at black.
    rgb *= max(1.0 + grain, 0.0);
    pbr_input.material.base_color = vec4(rgb * GROUND_REFLECTANCE, pbr_input.material.base_color.a);
    pbr_input.N = relief_normal(p, fw, pbr_input.N, strengths.z * weights.y);

    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color,
    );

@if(PREPASS_PIPELINE)
    let out = deferred_output(in, pbr_input);
@if(!PREPASS_PIPELINE)
    var out: FragmentOutput;
@if(!PREPASS_PIPELINE)
    out.color = apply_pbr_lighting(pbr_input);
@if(!PREPASS_PIPELINE)
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
