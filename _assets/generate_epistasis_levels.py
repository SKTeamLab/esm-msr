#!/usr/bin/env python3
"""Generate the 5-panel epistasis hierarchy schematic with exact test-split 2-way OLS variance decomposition.

Exact nested variance decomposition on Homology-Restricted MegaScale test doubles
(`tsuboyama_capped_test`, n = 12,455 doubles across 13 domains and 45 position pairs;
SS_tot = sum_i (y_i - y_bar)^2 = 8683.482 kcal^2/mol^2, Var(y) = 0.6972):
  1. Global smoother g_hat = smooth_on(dG_add, dddG, nbins=25):
       SS_global = SS_tot - sum_i (y_i - g_hat_i)^2 = 4644.551  (53.487% -> 53.5%)
       Beyond-global residual r_i = y_i - g_hat_i:   SS_beyond = 4038.931 (46.513% -> 46.5%)
  2. Position-pair mean mu_p = mean_{i in p} r_i (45 pairs, df = 45):
       SS_pair   = SS_beyond - sum_i (r_i - mu_{p(i)})^2 = 1898.521  (21.864% -> 21.9%)
  3. Line effects (exact 2-way OLS r_hat_2way = mu_p + alpha_{p,a} + beta_{p,b} per pair, df = 1,440):
       SS_line   = sum_i (r_i - mu_{p(i)})^2 - sum_i (r_i - r_hat_2way_i)^2 = 1512.061  (17.413% -> 17.4%)
  4. Residue-specific cell residual e_i = r_i - r_hat_2way_i (df = 10,970):
       SS_cell   = sum_i e_i^2 = 628.348  (7.236% -> 7.2%, MSE_cell = 0.05728, SD = 0.2393 kcal/mol)

Experimental noise band inside the 7.2% cell slice:
  - Lower bound (direct trypsin vs chymotrypsin 2-way OLS cell-residual split-half across all
    n = 11,752 non-sentinel test doubles, df = 10,285; r_tc = 0.3672, Spearman-Brown reliability = 0.537):
    noise = 46.3% of cell variance (3.35% of total SS), leaving 53.7% true cell signal (3.89% of total).
  - Upper bound (Tsuboyama et al. combined-protease replicate SD sigma = 0.20 kcal/mol projected onto
    df_cell / N = 10,970 / 12,455): noise = 69.8% of cell variance (5.05% of total SS), leaving 30.2%
    true cell signal (2.18% of total).

Writes:
  _assets/epistasis_levels_5panel_anova.svg
"""

from pathlib import Path


def make_epistasis_levels_5panel_anova() -> str:
    return '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1560 630" width="100%" height="100%" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <style>
      .bg { fill: #ffffff; }
      .panel-card { fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.5; rx: 10; }
      .panel-header-1 { fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.5; }
      .panel-header-2 { fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.5; }
      .panel-header-3 { fill: #fff7ed; stroke: #fdba74; stroke-width: 1.5; }
      .panel-header-4 { fill: #ecfdf5; stroke: #6ee7b7; stroke-width: 1.5; }
      .panel-header-5 { fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.5; }
      .title-text { font-size: 15px; font-weight: 700; fill: #0f172a; }
      .desc-text { font-size: 11px; font-weight: 500; fill: #475569; }
      .step-box { rx: 6; stroke-width: 1.3; }
      .step-title { font-size: 11px; font-weight: 700; }
      .axis-label { font-size: 10.5px; font-weight: 600; fill: #334155; }
      .small-label { font-size: 10px; font-weight: 500; fill: #475569; }
      .rho-box { fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.3; rx: 6; }
      .rho-top { font-size: 10.5px; font-weight: 600; fill: #475569; }
      .rho-bot { font-size: 11px; font-weight: 700; fill: #0f172a; }
      .anova-label { font-size: 10.5px; font-weight: 600; fill: #334155; }
      .anova-pct { font-size: 11px; font-weight: 700; fill: #ffffff; }
      .anova-pct-above { font-size: 10.5px; font-weight: 700; fill: #5b21b6; }
      .anova-pct-above-2 { font-size: 10.5px; font-weight: 700; fill: #1e3a8a; }
    </style>

    <!-- Cell-level bar fill (exact 2-way OLS cell residual = 7.236% -> 7.2% of SS_tot on test split, n=12,455):
         Outside noise under both bounds (true signal, 0..2.18% of total = 0..30.2% of cell bar): purple (#7c3aed)
         Between trypsin-chymotrypsin split noise (3.35%) and projected sigma=0.20 replicate noise (5.05%) (30.2%..53.7% of cell bar): gradient purple (#7c3aed) to black (#0f172a)
         Noise under both bounds (53.7%..100% of cell bar): black (#0f172a)
    -->
    <linearGradient id="cellNoiseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="30%" stop-color="#7c3aed"/>
      <stop offset="54%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>

  <rect width="1560" height="630" class="bg"/>

  <!-- ===================================================================== -->
  <!-- PANEL 1: NAIVE (x=15, w=280)                                          -->
  <!-- ===================================================================== -->
  <g transform="translate(15, 14)">
    <rect x="0" y="0" width="280" height="602" class="panel-card"/>
    <rect x="0" y="0" width="280" height="56" rx="10" class="panel-header-1"/>
    <text x="140" y="23" text-anchor="middle" class="title-text">1. Naive</text>
    <text x="140" y="43" text-anchor="middle" class="desc-text">Raw correlation across double mutants</text>

    <!-- Square scatter plot of raw dDDG_obs vs dDDG_pred -->
    <g transform="translate(52, 92)">
      <rect x="0" y="0" width="192" height="192" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="4"/>
      <!-- Diagonal y=x reference -->
      <line x1="16" y1="176" x2="176" y2="16" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,4"/>

      <!-- Axes -->
      <line x1="0" y1="192" x2="192" y2="192" stroke="#475569" stroke-width="1.5"/>
      <line x1="0" y1="0" x2="0" y2="192" stroke="#475569" stroke-width="1.5"/>

      <!-- Noisy scatter points forming a stretched oval along x=y, mixed across protein domains -->
      <!-- Domain 1 (blue) -->
      <circle cx="26" cy="148" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="42" cy="172" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="54" cy="118" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="68" cy="146" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="78" cy="94" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="92" cy="128" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="104" cy="68" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="118" cy="102" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="132" cy="48" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="148" cy="76" r="3.4" fill="#3b82f6" opacity="0.85"/>
      <circle cx="164" cy="34" r="3.4" fill="#3b82f6" opacity="0.85"/>

      <!-- Domain 2 (amber) -->
      <circle cx="34" cy="164" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="48" cy="136" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="62" cy="158" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="72" cy="108" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="86" cy="138" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="98" cy="82" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="112" cy="114" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="124" cy="62" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="140" cy="88" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="154" cy="40" r="3.4" fill="#f59e0b" opacity="0.85"/>
      <circle cx="172" cy="52" r="3.4" fill="#f59e0b" opacity="0.85"/>

      <!-- Domain M (teal) -->
      <circle cx="38" cy="128" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="56" cy="150" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="64" cy="100" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="82" cy="122" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="90" cy="74" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="106" cy="96" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="116" cy="54" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="130" cy="78" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="144" cy="34" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="160" cy="60" r="3.4" fill="#10b981" opacity="0.85"/>
      <circle cx="176" cy="24" r="3.4" fill="#10b981" opacity="0.85"/>

      <!-- Legend for domains inside plot -->
      <g transform="translate(10, 10)">
        <rect x="0" y="0" width="82" height="48" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" rx="4"/>
        <circle cx="11" cy="12" r="3.5" fill="#3b82f6"/>
        <text x="20" y="15" class="small-label">Domain 1</text>
        <circle cx="11" cy="25" r="3.5" fill="#f59e0b"/>
        <text x="20" y="28" class="small-label">Domain 2</text>
        <circle cx="11" cy="38" r="3.5" fill="#10b981"/>
        <text x="20" y="41" class="small-label">Domain M</text>
      </g>

      <!-- Axis labels -->
      <text x="96" y="214" text-anchor="middle" class="axis-label">Predicted δΔΔG</text>
      <text x="-96" y="-14" transform="rotate(-90)" text-anchor="middle" class="axis-label">Observed δΔΔG</text>
    </g>

    <text x="140" y="352" text-anchor="middle" class="axis-label">Raw departure from additivity</text>
    <text x="140" y="372" text-anchor="middle" class="small-label" font-weight="600">δΔΔG = ΔΔG(AB) − (ΔΔG(A) + ΔΔG(B))</text>

    <!-- Spearman Box -->
    <g transform="translate(20, 460)">
      <rect x="0" y="0" width="240" height="54" class="rho-box"/>
      <text x="120" y="21" text-anchor="middle" class="rho-top">Pool all data, then:</text>
      <text x="120" y="40" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction versus label)</text>
    </g>

    <!-- Bottom ANOVA Bar: Panel 1 shows ALL bars at full opacity (100% variance explained), keeping 53.5% in the blue bar -->
    <g transform="translate(20, 554)">
      <text x="0" y="-8" class="anova-label">Variance explained by level:</text>
      <rect x="0" y="0" width="128.4" height="26" fill="#2563eb" stroke="#1d4ed8" stroke-width="1.2" rx="2"/>
      <text x="64.2" y="17" text-anchor="middle" class="anova-pct">53.5%</text>
      <rect x="128.4" y="0" width="52.5" height="26" fill="#ea580c" stroke="#c2410c" stroke-width="1.2" rx="2"/>
      <rect x="180.9" y="0" width="41.8" height="26" fill="#059669" stroke="#047857" stroke-width="1.2" rx="2"/>
      <rect x="222.7" y="0" width="17.3" height="26" fill="url(#cellNoiseGrad)" stroke="#5b21b6" stroke-width="1.2" rx="2"/>
    </g>
  </g>

  <!-- ===================================================================== -->
  <!-- PANEL 2: SATURATION-SUBTRACTED (x=325, w=280)                         -->
  <!-- ===================================================================== -->
  <g transform="translate(325, 14)">
    <rect x="0" y="0" width="280" height="602" class="panel-card"/>
    <rect x="0" y="0" width="280" height="56" rx="10" class="panel-header-2"/>
    <text x="140" y="23" text-anchor="middle" class="title-text" fill="#1d4ed8">2. Saturation-subtracted</text>
    <text x="140" y="43" text-anchor="middle" class="desc-text">Correction for assay floor distortion</text>

    <!-- TOP: Flattened residual plot (after subtracting global curve) -->
    <g transform="translate(54, 72)">
      <rect x="0" y="0" width="184" height="106" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3" rx="4"/>
      <text x="92" y="15" text-anchor="middle" font-size="10" font-weight="700" fill="#1e3a8a">Flattened residuals (r)</text>

      <!-- Axes -->
      <line x1="0" y1="106" x2="184" y2="106" stroke="#475569" stroke-width="1.3"/>
      <line x1="0" y1="0" x2="0" y2="106" stroke="#475569" stroke-width="1.3"/>
      <text x="-53" y="-12" transform="rotate(-90)" text-anchor="middle" class="axis-label">Residual r</text>

      <!-- Flattened zero curve at y=58 -->
      <line x1="12" y1="58" x2="172" y2="58" stroke="#1e293b" stroke-width="2" stroke-dasharray="4,3"/>
      <text x="8" y="61" text-anchor="end" font-size="9.5" font-weight="600" fill="#475569">0</text>

      <!-- 10 points with exact vertical segments to y=58 -->
      <line x1="24" y1="58" x2="24" y2="40" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="24" cy="40" r="3.1" fill="#dc2626"/>

      <line x1="42" y1="58" x2="42" y2="74" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="42" cy="74" r="3.1" fill="#2563eb"/>

      <line x1="52" y1="58" x2="52" y2="65" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="52" cy="65" r="3.1" fill="#2563eb"/>

      <line x1="62" y1="58" x2="62" y2="36" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="62" cy="36" r="3.1" fill="#dc2626"/>

      <line x1="82" y1="58" x2="82" y2="76" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="82" cy="76" r="3.1" fill="#2563eb"/>

      <line x1="92" y1="58" x2="92" y2="51" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="92" cy="51" r="3.1" fill="#dc2626"/>

      <line x1="102" y1="58" x2="102" y2="42" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="102" cy="42" r="3.1" fill="#dc2626"/>

      <line x1="122" y1="58" x2="122" y2="78" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="122" cy="78" r="3.1" fill="#2563eb"/>

      <line x1="142" y1="58" x2="142" y2="44" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="142" cy="44" r="3.1" fill="#dc2626"/>

      <line x1="160" y1="58" x2="160" y2="72" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="160" cy="72" r="3.1" fill="#2563eb"/>
    </g>

    <!-- Unlabelled double-sided vertical arrow between flattened plot (top) and global curve plot (bottom) -->
    <line x1="146" y1="188" x2="146" y2="216" stroke="#1d4ed8" stroke-width="2.2"/>
    <polygon points="141.5,190 146,181 150.5,190" fill="#1d4ed8"/>
    <polygon points="141.5,214 146,223 150.5,214" fill="#1d4ed8"/>

    <!-- BOTTOM: Square global curve box (184 x 184) -->
    <g transform="translate(54, 228)">
      <rect x="0" y="0" width="184" height="184" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="4"/>
      <line x1="0" y1="156" x2="184" y2="156" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>
      <line x1="0" y1="184" x2="184" y2="184" stroke="#475569" stroke-width="1.5"/>
      <line x1="0" y1="0" x2="0" y2="184" stroke="#475569" stroke-width="1.5"/>

      <text x="92" y="16" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b">Global curve E[δΔΔG | ΔG(add)]</text>

      <!-- All 10 points with vertical lines anchored at the exact curve vertex y_curve(x) -->
      <line x1="24" y1="47.00" x2="24" y2="29.00" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="24" cy="29.00" r="3.1" fill="#dc2626"/>

      <line x1="42" y1="66.16" x2="42" y2="82.16" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="42" cy="82.16" r="3.1" fill="#2563eb"/>

      <line x1="52" y1="76.09" x2="52" y2="83.09" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="52" cy="83.09" r="3.1" fill="#2563eb"/>

      <line x1="62" y1="85.59" x2="62" y2="63.59" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="62" cy="63.59" r="3.1" fill="#dc2626"/>

      <line x1="82" y1="103.02" x2="82" y2="121.02" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="82" cy="121.02" r="3.1" fill="#2563eb"/>

      <line x1="92" y1="110.97" x2="92" y2="103.97" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="92" cy="103.97" r="3.1" fill="#dc2626"/>

      <line x1="102" y1="118.32" x2="102" y2="102.32" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="102" cy="102.32" r="3.1" fill="#dc2626"/>

      <line x1="122" y1="131.33" x2="122" y2="151.33" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="122" cy="151.33" r="3.1" fill="#2563eb"/>

      <line x1="142" y1="141.82" x2="142" y2="127.82" stroke="#dc2626" stroke-width="1.8"/>
      <circle cx="142" cy="127.82" r="3.1" fill="#dc2626"/>

      <line x1="160" y1="149.02" x2="160" y2="163.02" stroke="#2563eb" stroke-width="1.8"/>
      <circle cx="160" cy="163.02" r="3.1" fill="#2563eb"/>

      <!-- Global curve polyline -->
      <polyline points="16,38.00 20,42.53 24,47.00 28,51.40 32,55.72 36,59.96 42,66.16 48,72.16 52,76.09 56,79.94 62,85.59 70,92.81 76,97.99 82,103.02 88,107.88 92,110.97 96,114.12 102,118.32 108,122.48 116,127.67 122,131.33 128,134.81 136,139.09 142,141.82 148,144.36 154,146.78 160,149.02 164,150.33 168,151.42" fill="none" stroke="#1e293b" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Axis labels -->
      <text x="92" y="204" text-anchor="middle" class="axis-label">Additive stability ΔG(add)</text>
      <text x="-92" y="-14" transform="rotate(-90)" text-anchor="middle" class="axis-label">δΔΔG</text>
    </g>

    <!-- Spearman Box -->
    <g transform="translate(20, 460)">
      <rect x="0" y="0" width="240" height="54" class="rho-box"/>
      <text x="120" y="21" text-anchor="middle" class="rho-top">Pool all data, then:</text>
      <text x="120" y="40" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction versus label)</text>
    </g>

    <!-- Bottom ANOVA Bar: Panel 2 highlights orange + green + purple/black together (46.5%), with blue at ~35% opacity -->
    <g transform="translate(20, 554)">
      <text x="0" y="-8" class="anova-label">Variance explained by level:</text>
      <rect x="0" y="0" width="128.4" height="26" fill="#2563eb" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="128.4" y="0" width="52.5" height="26" fill="#ea580c" stroke="#c2410c" stroke-width="1.2" rx="2"/>
      <rect x="180.9" y="0" width="41.8" height="26" fill="#059669" stroke="#047857" stroke-width="1.2" rx="2"/>
      <rect x="222.7" y="0" width="17.3" height="26" fill="url(#cellNoiseGrad)" stroke="#5b21b6" stroke-width="1.2" rx="2"/>
      <text x="196.0" y="-8" text-anchor="middle" class="anova-pct-above-2">46.5%</text>
    </g>
  </g>

  <!-- ===================================================================== -->
  <!-- PANEL 3: PAIR LEVEL (x=635, w=280)                                    -->
  <!-- ===================================================================== -->
  <g transform="translate(635, 14)">
    <rect x="0" y="0" width="280" height="602" class="panel-card"/>
    <rect x="0" y="0" width="280" height="56" rx="10" class="panel-header-3"/>
    <text x="140" y="23" text-anchor="middle" class="title-text" fill="#c2410c">3. Pair level</text>
    <text x="140" y="43" text-anchor="middle" class="desc-text">Average magnitude and sign position pair</text>

    <!-- Starting point box (one text line) receiving arrow from Panel 2 -->
    <g transform="translate(28, 72)">
      <rect x="0" y="0" width="224" height="30" class="step-box" fill="#eff6ff" stroke="#93c5fd"/>
      <text x="112" y="19" text-anchor="middle" class="step-title" fill="#1e3a8a">Saturation-corrected data</text>
    </g>

    <!-- Arrow down to Step 1 -->
    <line x1="140" y1="104" x2="140" y2="120" stroke="#475569" stroke-width="1.8"/>
    <polygon points="136,118 144,118 140,125" fill="#475569"/>

    <!-- Step 1: Stacked red-white-blue pair matrices -->
    <g transform="translate(24, 128)">
      <rect x="0" y="0" width="232" height="134" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="6"/>

      <g transform="translate(76, 32)">
        <text x="40" y="-10" text-anchor="middle" class="small-label" font-weight="600">site j</text>
        <text x="-10" y="44" text-anchor="end" class="small-label" font-weight="600">site i</text>

        <!-- Back matrices in stack -->
        <rect x="10" y="-6" width="80" height="80" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
        <rect x="5" y="-3" width="80" height="80" fill="#ffffff" stroke="#94a3b8" stroke-width="1"/>
        <!-- Front matrix -->
        <rect x="0" y="0" width="80" height="80" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>

        <!-- 4x4 non-symmetric red-white-blue cells -->
        <g transform="translate(3, 3)">
          <!-- Row 1 -->
          <rect x="0" y="0" width="17" height="17" fill="#dc2626"/>
          <rect x="19" y="0" width="17" height="17" fill="#fca5a5"/>
          <rect x="38" y="0" width="17" height="17" fill="#f87171"/>
          <rect x="57" y="0" width="17" height="17" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.5"/>

          <!-- Row 2 -->
          <rect x="0" y="19" width="17" height="17" fill="#ef4444"/>
          <rect x="19" y="19" width="17" height="17" fill="#1d4ed8"/>
          <rect x="38" y="19" width="17" height="17" fill="#fca5a5"/>
          <rect x="57" y="19" width="17" height="17" fill="#bfdbfe"/>

          <!-- Row 3 -->
          <rect x="0" y="38" width="17" height="17" fill="#f87171"/>
          <rect x="19" y="38" width="17" height="17" fill="#1e40af"/>
          <rect x="38" y="38" width="17" height="17" fill="#ef4444"/>
          <rect x="57" y="38" width="17" height="17" fill="#3b82f6"/>

          <!-- Row 4 -->
          <rect x="0" y="57" width="17" height="17" fill="#fca5a5"/>
          <rect x="19" y="57" width="17" height="17" fill="#f87171"/>
          <rect x="38" y="57" width="17" height="17" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.5"/>
          <rect x="57" y="57" width="17" height="17" fill="#93c5fd"/>
        </g>
      </g>
    </g>

    <!-- Arrow down to Step 2 -->
    <line x1="140" y1="264" x2="140" y2="280" stroke="#475569" stroke-width="1.8"/>
    <polygon points="136,278 144,278 140,285" fill="#475569"/>

    <!-- Step 2: Mean of each corrected pair matrix -->
    <g transform="translate(24, 288)">
      <rect x="0" y="0" width="232" height="152" fill="#fff7ed" stroke="#fed7aa" stroke-width="1.2" rx="6"/>
      <text x="116" y="18" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a3412">Mean of each corrected pair matrix</text>

      <!-- Pair 1 (net positive -> red mean) -->
      <g transform="translate(30, 32)">
        <rect x="0" y="0" width="26" height="26" fill="#ffffff" stroke="#475569" stroke-width="1"/>
        <rect x="2" y="2" width="10" height="10" fill="#dc2626"/>
        <rect x="14" y="2" width="10" height="10" fill="#fca5a5"/>
        <rect x="2" y="14" width="10" height="10" fill="#ef4444"/>
        <rect x="14" y="14" width="10" height="10" fill="#1d4ed8"/>

        <line x1="34" y1="13" x2="68" y2="13" stroke="#64748b" stroke-width="1.5"/>
        <polygon points="66,9.5 73,13 66,16.5" fill="#64748b"/>

        <rect x="80" y="2" width="32" height="22" rx="4" fill="#ef4444" stroke="#b91c1c" stroke-width="1.2"/>
        <text x="96" y="17" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">m₁</text>
        <text x="124" y="17" class="small-label">pair 1</text>
      </g>

      <!-- Pair 2 (net negative -> blue mean) -->
      <g transform="translate(30, 68)">
        <rect x="0" y="0" width="26" height="26" fill="#ffffff" stroke="#475569" stroke-width="1"/>
        <rect x="2" y="2" width="10" height="10" fill="#3b82f6"/>
        <rect x="14" y="2" width="10" height="10" fill="#fca5a5"/>
        <rect x="2" y="14" width="10" height="10" fill="#1d4ed8"/>
        <rect x="14" y="14" width="10" height="10" fill="#60a5fa"/>

        <line x1="34" y1="13" x2="68" y2="13" stroke="#64748b" stroke-width="1.5"/>
        <polygon points="66,9.5 73,13 66,16.5" fill="#64748b"/>

        <rect x="80" y="2" width="32" height="22" rx="4" fill="#3b82f6" stroke="#1d4ed8" stroke-width="1.2"/>
        <text x="96" y="17" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">m₂</text>
        <text x="124" y="17" class="small-label">pair 2</text>
      </g>

      <!-- Vertical ellipsis -->
      <text x="126" y="110" text-anchor="middle" font-size="12" font-weight="700" fill="#64748b">⋮</text>

      <!-- Pair N (mild positive -> light red mean) -->
      <g transform="translate(30, 116)">
        <rect x="0" y="0" width="26" height="26" fill="#ffffff" stroke="#475569" stroke-width="1"/>
        <rect x="2" y="2" width="10" height="10" fill="#fca5a5"/>
        <rect x="14" y="2" width="10" height="10" fill="#f8fafc"/>
        <rect x="2" y="14" width="10" height="10" fill="#93c5fd"/>
        <rect x="14" y="14" width="10" height="10" fill="#ef4444"/>

        <line x1="34" y1="13" x2="68" y2="13" stroke="#64748b" stroke-width="1.5"/>
        <polygon points="66,9.5 73,13 66,16.5" fill="#64748b"/>

        <rect x="80" y="2" width="32" height="22" rx="4" fill="#fca5a5" stroke="#dc2626" stroke-width="1.2"/>
        <text x="92" y="17" text-anchor="middle" font-size="10.5" font-weight="700" fill="#7f1d1d">m</text>
        <text x="101" y="19" text-anchor="middle" font-size="7.5" font-weight="700" fill="#7f1d1d">N</text>
        <text x="124" y="17" class="small-label">pair N</text>
      </g>
    </g>

    <!-- Spearman Box -->
    <g transform="translate(20, 460)">
      <rect x="0" y="0" width="240" height="54" class="rho-box"/>
      <text x="120" y="21" text-anchor="middle" class="rho-top">Pool all pairs, then:</text>
      <text x="120" y="40" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction versus label)</text>
    </g>

    <!-- Bottom ANOVA Bar: Panel 3 highlights 21.9% in orange, others at ~35% opacity -->
    <g transform="translate(20, 554)">
      <text x="0" y="-8" class="anova-label">Variance explained by level:</text>
      <rect x="0" y="0" width="128.4" height="26" fill="#2563eb" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="128.4" y="0" width="52.5" height="26" fill="#ea580c" stroke="#c2410c" stroke-width="1.2" rx="2"/>
      <text x="154.6" y="17" text-anchor="middle" class="anova-pct">21.9%</text>
      <rect x="180.9" y="0" width="41.8" height="26" fill="#059669" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="222.7" y="0" width="17.3" height="26" fill="url(#cellNoiseGrad)" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
    </g>
  </g>

  <!-- ===================================================================== -->
  <!-- PANEL 4: LINE LEVEL (x=945, w=280)                                    -->
  <!-- ===================================================================== -->
  <g transform="translate(945, 14)">
    <rect x="0" y="0" width="280" height="602" class="panel-card"/>
    <rect x="0" y="0" width="280" height="56" rx="10" class="panel-header-4"/>
    <text x="140" y="23" text-anchor="middle" class="title-text" fill="#047857">4. Line level</text>
    <text x="140" y="43" text-anchor="middle" class="desc-text">Average offset caused by partner identity</text>

    <!-- Top annotation receiving merged arrows from Panel 3 -->
    <g transform="translate(24, 72)">
      <rect x="0" y="0" width="232" height="30" class="step-box" fill="#ecfdf5" stroke="#6ee7b7"/>
      <text x="116" y="19" text-anchor="middle" class="step-title" fill="#065f46">Saturation- and pair-corrected data</text>
    </g>

    <!-- Arrow down to Top diagram -->
    <line x1="140" y1="104" x2="140" y2="120" stroke="#475569" stroke-width="1.8"/>
    <polygon points="136,118 144,118 140,125" fill="#475569"/>

    <!-- TOP SUBPLOT: Same 4x4 matrix as Panel 3 (outside graph axes), columns lined up with bottom plot -->
    <g transform="translate(24, 128)">
      <rect x="0" y="0" width="232" height="136" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="6"/>
      <text x="42" y="48" text-anchor="end" class="small-label" font-weight="600">site i</text>

      <!-- Col 1 (b1, x_center=66): strongly red -->
      <g transform="translate(57, 12)">
        <rect x="0" y="0" width="18" height="16" fill="#dc2626" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="18" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="18" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="18" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <line x1="9" y1="71" x2="9" y2="87" stroke="#475569" stroke-width="1.5"/>
        <polygon points="6,85 12,85 9,91" fill="#475569"/>
        <rect x="0" y="94" width="18" height="18" rx="2" fill="#ef4444" stroke="#991b1c" stroke-width="1.2"/>
      </g>

      <!-- Col 2 (b2, x_center=108): 2 red cells & 2 blue cells -> pale blue / nearly white mean -->
      <g transform="translate(99, 12)">
        <rect x="0" y="0" width="18" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="18" height="16" fill="#1d4ed8" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="18" height="16" fill="#1e40af" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="18" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <line x1="9" y1="71" x2="9" y2="87" stroke="#475569" stroke-width="1.5"/>
        <polygon points="6,85 12,85 9,91" fill="#475569"/>
        <rect x="0" y="94" width="18" height="18" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
      </g>

      <!-- Col 3 (b3, x_center=150): mildly red -->
      <g transform="translate(141, 12)">
        <rect x="0" y="0" width="18" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="18" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="18" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="18" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
        <line x1="9" y1="71" x2="9" y2="87" stroke="#475569" stroke-width="1.5"/>
        <polygon points="6,85 12,85 9,91" fill="#475569"/>
        <rect x="0" y="94" width="18" height="18" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
      </g>

      <!-- Col 4 (b4, x_center=192): mildly blue -->
      <g transform="translate(183, 12)">
        <rect x="0" y="0" width="18" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="18" height="16" fill="#bfdbfe" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="18" height="16" fill="#3b82f6" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="18" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.9"/>
        <line x1="9" y1="71" x2="9" y2="87" stroke="#475569" stroke-width="1.5"/>
        <polygon points="6,85 12,85 9,91" fill="#475569"/>
        <rect x="0" y="94" width="18" height="18" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
      </g>
    </g>

    <!-- Arrow down to Bottom plot -->
    <line x1="140" y1="266" x2="140" y2="282" stroke="#475569" stroke-width="1.8"/>
    <polygon points="136,280 144,280 140,287" fill="#475569"/>

    <!-- BOTTOM SUBPLOT: Plot those means on axes with arrows from 0 line to plotted colored squares -->
    <g transform="translate(24, 290)">
      <rect x="0" y="0" width="232" height="154" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="6"/>

      <!-- Zero baseline at y=68 -->
      <line x1="42" y1="68" x2="216" y2="68" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>
      <text x="36" y="72" text-anchor="end" font-size="9.5" font-weight="600" fill="#64748b">0</text>

      <!-- Y-axis -->
      <line x1="42" y1="14" x2="42" y2="122" stroke="#475569" stroke-width="1.5"/>
      <text x="-68" y="16" transform="rotate(-90)" text-anchor="middle" font-size="8.8" font-weight="600" fill="#334155">Offset over site i mutants</text>

      <!-- Partner b1 (x=66) -->
      <g transform="translate(66, 0)">
        <line x1="0" y1="68" x2="0" y2="43" stroke="#dc2626" stroke-width="1.8"/>
        <polygon points="-3.5,45 3.5,45 0,38" fill="#dc2626"/>
        <rect x="-9" y="19" width="18" height="18" rx="2" fill="#ef4444" stroke="#991b1b" stroke-width="1.2"/>
        <text x="0" y="135" text-anchor="middle" class="small-label" font-weight="700">b₁</text>
      </g>

      <!-- Partner b2 (x=108): pale blue / nearly white square just below 0 -->
      <g transform="translate(108, 0)">
        <rect x="-9" y="65" width="18" height="18" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
        <text x="0" y="135" text-anchor="middle" class="small-label" font-weight="700">b₂</text>
      </g>

      <!-- Partner b3 (x=150) -->
      <g transform="translate(150, 0)">
        <line x1="0" y1="68" x2="0" y2="58" stroke="#dc2626" stroke-width="1.8"/>
        <polygon points="-3.5,60 3.5,60 0,54" fill="#dc2626"/>
        <rect x="-9" y="35" width="18" height="18" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
        <text x="0" y="135" text-anchor="middle" class="small-label" font-weight="700">b₃</text>
      </g>

      <!-- Partner b4 (x=192) -->
      <g transform="translate(192, 0)">
        <line x1="0" y1="68" x2="0" y2="78" stroke="#2563eb" stroke-width="1.8"/>
        <polygon points="-3.5,76 3.5,76 0,82" fill="#2563eb"/>
        <rect x="-9" y="83" width="18" height="18" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
        <text x="0" y="135" text-anchor="middle" class="small-label" font-weight="700">b₄</text>
      </g>

      <text x="129" y="148" text-anchor="middle" font-size="9.5" font-weight="600" fill="#475569">Partner identity at site j</text>
    </g>

    <!-- Spearman Box -->
    <g transform="translate(20, 460)">
      <rect x="0" y="0" width="240" height="54" class="rho-box"/>
      <text x="120" y="21" text-anchor="middle" class="rho-top">Pool all lines (rows and cols), then:</text>
      <text x="120" y="40" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction versus label)</text>
    </g>

    <!-- Bottom ANOVA Bar: Panel 4 highlights 17.4% in green, others at ~35% opacity -->
    <g transform="translate(20, 554)">
      <text x="0" y="-8" class="anova-label">Variance explained by level:</text>
      <rect x="0" y="0" width="128.4" height="26" fill="#2563eb" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="128.4" y="0" width="52.5" height="26" fill="#ea580c" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="180.9" y="0" width="41.8" height="26" fill="#059669" stroke="#047857" stroke-width="1.2" rx="2"/>
      <text x="201.8" y="17" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">17.4%</text>
      <rect x="222.7" y="0" width="17.3" height="26" fill="url(#cellNoiseGrad)" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
    </g>
  </g>

  <!-- ===================================================================== -->
  <!-- PANEL 5: CELL LEVEL (x=1255, w=290)                                   -->
  <!-- ===================================================================== -->
  <g transform="translate(1255, 14)">
    <rect x="0" y="0" width="290" height="602" class="panel-card"/>
    <rect x="0" y="0" width="290" height="56" rx="10" class="panel-header-5"/>
    <text x="145" y="23" text-anchor="middle" class="title-text" fill="#6d28d9">5. Cell level</text>
    <text x="145" y="43" text-anchor="middle" class="desc-text">Isolate pair-identity-dependent effects</text>

    <!-- Top annotation receiving merged arrows from Panel 4 -->
    <g transform="translate(18, 72)">
      <rect x="0" y="0" width="254" height="30" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
      <text x="127" y="19" text-anchor="middle" class="step-title" fill="#5b21b6">Saturation-, pair- and line-corrected data</text>
    </g>

    <!-- Arrow down to Subplot 1 -->
    <line x1="145" y1="104" x2="145" y2="120" stroke="#475569" stroke-width="1.8"/>
    <polygon points="141,118 149,118 145,125" fill="#475569"/>

    <!-- SUBPLOT 1: Full double-centered matrix with arrows to white row & col mean vectors (= 0) -->
    <g transform="translate(22, 128)">
      <rect x="0" y="0" width="246" height="142" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="6"/>
      <text x="123" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">Centered matrix (row &amp; col means = 0)</text>

      <g transform="translate(56, 24)">
        <rect x="0" y="0" width="76" height="76" fill="#ffffff" stroke="#334155" stroke-width="1.3"/>

        <g transform="translate(3, 3)">
          <!-- Row 1 -->
          <rect x="0" y="0" width="16" height="16" fill="#ef4444"/>
          <rect x="18" y="0" width="16" height="16" fill="#fca5a5"/>
          <rect x="36" y="0" width="16" height="16" fill="#93c5fd"/>
          <rect x="54" y="0" width="16" height="16" fill="#3b82f6"/>
          <!-- Row 2 -->
          <rect x="0" y="18" width="16" height="16" fill="#fca5a5"/>
          <rect x="18" y="18" width="16" height="16" fill="#3b82f6"/>
          <rect x="36" y="18" width="16" height="16" fill="#ef4444"/>
          <rect x="54" y="18" width="16" height="16" fill="#93c5fd"/>
          <!-- Row 3 -->
          <rect x="0" y="36" width="16" height="16" fill="#93c5fd"/>
          <rect x="18" y="36" width="16" height="16" fill="#3b82f6"/>
          <rect x="36" y="36" width="16" height="16" fill="#fca5a5"/>
          <rect x="54" y="36" width="16" height="16" fill="#ef4444"/>
          <!-- Row 4 -->
          <rect x="0" y="54" width="16" height="16" fill="#3b82f6"/>
          <rect x="18" y="54" width="16" height="16" fill="#ef4444"/>
          <rect x="36" y="54" width="16" height="16" fill="#3b82f6"/>
          <rect x="54" y="54" width="16" height="16" fill="#fca5a5"/>
        </g>

        <!-- Arrows to the right -> White 4x1 column vector (row means = 0) -->
        <g transform="translate(80, 3)">
          <line x1="0" y1="8" x2="14" y2="8" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="12,5.5 17,8 12,10.5" fill="#64748b"/>
          <line x1="0" y1="26" x2="14" y2="26" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="12,23.5 17,26 12,28.5" fill="#64748b"/>
          <line x1="0" y1="44" x2="14" y2="44" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="12,41.5 17,44 12,46.5" fill="#64748b"/>
          <line x1="0" y1="62" x2="14" y2="62" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="12,59.5 17,62 12,64.5" fill="#64748b"/>

          <rect x="20" y="0" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="20" y="18" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="20" y="36" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="20" y="54" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <text x="42" y="39" font-size="9.5" font-weight="600" fill="#475569">= 0</text>
        </g>

        <!-- Arrows down -> White 1x4 row vector (col means = 0) -->
        <g transform="translate(3, 80)">
          <line x1="8" y1="0" x2="8" y2="12" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="5.5,10 10.5,10 8,15" fill="#64748b"/>
          <line x1="26" y1="0" x2="26" y2="12" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="23.5,10 28.5,10 26,15" fill="#64748b"/>
          <line x1="44" y1="0" x2="44" y2="12" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="41.5,10 46.5,10 44,15" fill="#64748b"/>
          <line x1="62" y1="0" x2="62" y2="12" stroke="#64748b" stroke-width="1.3"/>
          <polygon points="59.5,10 64.5,10 62,15" fill="#64748b"/>

          <rect x="0" y="17" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="18" y="17" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="36" y="17" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <rect x="54" y="17" width="16" height="16" fill="#ffffff" stroke="#475569" stroke-width="1"/>
          <text x="76" y="29" font-size="9.5" font-weight="600" fill="#475569">= 0</text>
        </g>
      </g>
    </g>

    <!-- Arrow down to Subplot 2 -->
    <line x1="145" y1="272" x2="145" y2="288" stroke="#475569" stroke-width="1.8"/>
    <polygon points="141,286 149,286 145,293" fill="#475569"/>

    <!-- SUBPLOT 2: Pool all interactions -->
    <g transform="translate(22, 296)">
      <rect x="0" y="0" width="246" height="148" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2" rx="6"/>
      <text x="123" y="18" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">Pool all interactions</text>

      <!-- Left: Stack of corrected pair matrices -->
      <g transform="translate(22, 42)">
        <rect x="10" y="-8" width="64" height="64" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
        <rect x="5" y="-4" width="64" height="64" fill="#ffffff" stroke="#94a3b8" stroke-width="1"/>
        <rect x="0" y="0" width="64" height="64" fill="#ffffff" stroke="#334155" stroke-width="1.3"/>

        <g transform="translate(3, 3)">
          <!-- Row 1 -->
          <rect x="0" y="0" width="13" height="13" fill="#ef4444"/>
          <rect x="15" y="0" width="13" height="13" fill="#fca5a5"/>
          <rect x="30" y="0" width="13" height="13" fill="#93c5fd"/>
          <rect x="45" y="0" width="13" height="13" fill="#3b82f6"/>
          <!-- Row 2 -->
          <rect x="0" y="15" width="13" height="13" fill="#fca5a5"/>
          <rect x="15" y="15" width="13" height="13" fill="#3b82f6"/>
          <rect x="30" y="15" width="13" height="13" fill="#ef4444"/>
          <rect x="45" y="15" width="13" height="13" fill="#93c5fd"/>
          <!-- Row 3 -->
          <rect x="0" y="30" width="13" height="13" fill="#93c5fd"/>
          <rect x="15" y="30" width="13" height="13" fill="#3b82f6"/>
          <rect x="30" y="30" width="13" height="13" fill="#fca5a5"/>
          <rect x="45" y="30" width="13" height="13" fill="#ef4444"/>
          <!-- Row 4 -->
          <rect x="0" y="45" width="13" height="13" fill="#3b82f6"/>
          <rect x="15" y="45" width="13" height="13" fill="#ef4444"/>
          <rect x="30" y="45" width="13" height="13" fill="#3b82f6"/>
          <rect x="45" y="45" width="13" height="13" fill="#fca5a5"/>
        </g>
      </g>

      <!-- Arrow from stack to random pile of cells -->
      <line x1="104" y1="74" x2="132" y2="74" stroke="#5b21b6" stroke-width="1.8"/>
      <polygon points="130,70 138,74 130,78" fill="#5b21b6"/>

      <!-- Right: Random pile of different colored cells -->
      <g transform="translate(148, 34)">
        <rect x="8" y="4" width="13" height="13" fill="#ef4444" stroke="#334155" stroke-width="0.9" transform="rotate(-14 14 10)"/>
        <rect x="28" y="2" width="13" height="13" fill="#3b82f6" stroke="#334155" stroke-width="0.9" transform="rotate(18 34 8)"/>
        <rect x="50" y="8" width="13" height="13" fill="#fca5a5" stroke="#334155" stroke-width="0.9" transform="rotate(-8 56 14)"/>

        <rect x="2" y="24" width="13" height="13" fill="#93c5fd" stroke="#334155" stroke-width="0.9" transform="rotate(22 8 30)"/>
        <rect x="22" y="20" width="13" height="13" fill="#ffffff" stroke="#334155" stroke-width="0.9" transform="rotate(-12 28 26)"/>
        <rect x="42" y="24" width="13" height="13" fill="#dc2626" stroke="#334155" stroke-width="0.9" transform="rotate(15 48 30)"/>
        <rect x="60" y="22" width="13" height="13" fill="#2563eb" stroke="#334155" stroke-width="0.9" transform="rotate(-19 66 28)"/>

        <rect x="10" y="42" width="13" height="13" fill="#f87171" stroke="#334155" stroke-width="0.9" transform="rotate(-9 16 48)"/>
        <rect x="30" y="38" width="13" height="13" fill="#60a5fa" stroke="#334155" stroke-width="0.9" transform="rotate(25 36 44)"/>
        <rect x="52" y="42" width="13" height="13" fill="#bfdbfe" stroke="#334155" stroke-width="0.9" transform="rotate(-16 58 48)"/>

        <rect x="4" y="60" width="13" height="13" fill="#1d4ed8" stroke="#334155" stroke-width="0.9" transform="rotate(11 10 66)"/>
        <rect x="24" y="58" width="13" height="13" fill="#fecaca" stroke="#334155" stroke-width="0.9" transform="rotate(-21 30 64)"/>
        <rect x="44" y="62" width="13" height="13" fill="#ef4444" stroke="#334155" stroke-width="0.9" transform="rotate(9 50 68)"/>
        <rect x="62" y="56" width="13" height="13" fill="#93c5fd" stroke="#334155" stroke-width="0.9" transform="rotate(-12 68 62)"/>
      </g>
    </g>

    <!-- Spearman Box -->
    <g transform="translate(25, 460)">
      <rect x="0" y="0" width="240" height="54" class="rho-box"/>
      <text x="120" y="21" text-anchor="middle" class="rho-top">Pool all cells, then:</text>
      <text x="120" y="40" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction versus label)</text>
    </g>

    <!-- Bottom ANOVA Bar: Panel 5 highlights 7.2% with purple -> gradient -> black noise split, others at ~35% opacity -->
    <g transform="translate(25, 554)">
      <text x="0" y="-8" class="anova-label">Variance explained by level:</text>
      <rect x="0" y="0" width="128.4" height="26" fill="#2563eb" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="128.4" y="0" width="52.5" height="26" fill="#ea580c" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="180.9" y="0" width="41.8" height="26" fill="#059669" opacity="0.35" stroke="#cbd5e1" stroke-width="0.8" rx="2"/>
      <rect x="222.7" y="0" width="17.3" height="26" fill="url(#cellNoiseGrad)" stroke="#5b21b6" stroke-width="1.2" rx="2"/>
      <text x="231.4" y="-8" text-anchor="middle" class="anova-pct-above">7.2%</text>
    </g>
  </g>

  <!-- ===================================================================== -->
  <!-- UNLABELLED INTER-PANEL ARROWS (DRAWN ON TOP OF CARDS)                 -->
  <!-- ===================================================================== -->

  <!-- Panel 2 (top flattened plot) -> Panel 3 (top starting box) -->
  <line x1="563" y1="101" x2="656" y2="101" stroke="#2563eb" stroke-width="2.2"/>
  <polygon points="654,96.5 663,101 654,105.5" fill="#2563eb"/>

  <!-- Panel 3 -> Panel 4: Two arrows (from pair matrices and from pair means) merging into top box of Panel 4 -->
  <path d="M 891 206 L 930 206 L 930 101 L 962 101" fill="none" stroke="#ea580c" stroke-width="2.2"/>
  <path d="M 891 376 L 930 376 L 930 101" fill="none" stroke="#ea580c" stroke-width="2.2"/>
  <circle cx="930" cy="206" r="3" fill="#ea580c"/>
  <polygon points="960,96.5 969,101 960,105.5" fill="#ea580c"/>

  <!-- Panel 4 -> Panel 5: Two arrows (from top box of Panel 4 and from line-offset plot in Panel 4) merging into top box of Panel 5 -->
  <path d="M 1201 101 L 1266 101" fill="none" stroke="#059669" stroke-width="2.2"/>
  <path d="M 1201 380 L 1240 380 L 1240 101" fill="none" stroke="#059669" stroke-width="2.2"/>
  <circle cx="1240" cy="101" r="3" fill="#059669"/>
  <polygon points="1264,96.5 1273,101 1264,105.5" fill="#059669"/>
</svg>
'''


def _anova_bar_5row(x: float, y: float, w: float, active_level: int) -> str:
    """Render a full-width ANOVA variance-explained bar (53.5% / 21.9% / 17.4% / 7.2%) with >=18px labels."""
    # Exact nested SS_tot shares: global=0.53487, pair=0.21864, line=0.17413, cell=0.07236
    w1 = w * 0.53487
    w2 = w * 0.21864
    w3 = w * 0.17413
    w4 = w - w1 - w2 - w3
    h = 30.0
    op1 = "1.0" if active_level == 1 else "0.28"
    op2 = "1.0" if active_level in (2, 3) else "0.28"
    op3 = "1.0" if active_level in (2, 4) else "0.28"
    op4 = "1.0" if active_level in (2, 5) else "0.35"

    parts = [
        f'<g transform="translate({x:.1f}, {y:.1f})">',
        '  <text x="0" y="-10" class="anova-label">Variance explained:</text>',
        f'  <rect x="0" y="0" width="{w1:.1f}" height="{h:.1f}" fill="#2563eb" opacity="{op1}" stroke="#ffffff" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1:.1f}" y="0" width="{w2:.1f}" height="{h:.1f}" fill="#ea580c" opacity="{op2}" stroke="#ffffff" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2:.1f}" y="0" width="{w3:.1f}" height="{h:.1f}" fill="#059669" opacity="{op3}" stroke="#ffffff" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2+w3:.1f}" y="0" width="{w4:.1f}" height="{h:.1f}" fill="url(#cellNoiseGrad)" opacity="{op4}" stroke="#5b21b6" stroke-width="1.2" rx="3"/>',
    ]
    if active_level == 1:
        parts.append(f'  <text x="{w1/2:.1f}" y="21" text-anchor="middle" class="anova-pct">53.5%</text>')
    elif active_level == 2:
        # Bracket/highlight over the remaining 46.5% (pair + partner + interaction)
        parts.append(f'  <rect x="{w1:.1f}" y="0" width="{w-w1:.1f}" height="{h:.1f}" fill="none" stroke="#1d4ed8" stroke-width="2.2" rx="3"/>')
        parts.append(f'  <text x="{w:.1f}" y="-10" text-anchor="end" class="anova-pct-above-2">46.5% residual</text>')
    elif active_level == 3:
        parts.append(f'  <text x="{w1 + w2/2:.1f}" y="21" text-anchor="middle" class="anova-pct">21.9%</text>')
    elif active_level == 4:
        parts.append(f'  <text x="{w1 + w2 + w3/2:.1f}" y="21" text-anchor="middle" class="anova-pct">17.4%</text>')
    elif active_level == 5:
        parts.append(f'  <text x="{w:.1f}" y="-10" text-anchor="end" class="anova-pct-above">7.2%</text>')
    parts.append('</g>')
    return "\n".join(parts)


def make_epistasis_levels_5row_anova() -> str:
    """Generate a 5-row vertical stack of landscape explanation cards (820 x 1696) for rotated Figure 2e.

    Designed for side-by-side placement to the right of Figure 2d's 5 stacked horizontal bar charts.
    All typography is 18.0-21.5 px (>= 5.1 apparent pt when displayed at Nature 180 mm page width).
    """
    W, H = 820, 1696
    cw, ch = 804, 312
    ys = [8, 350, 692, 1034, 1376]

    # Helper for 4x4 colored heatmap matrix
    def _mat4(mx: float, my: float, cell: float, colors: list[list[str]]) -> str:
        out = [f'<g transform="translate({mx:.1f}, {my:.1f})">']
        out.append(f'  <rect x="-3" y="-3" width="{cell*4+6:.1f}" height="{cell*4+6:.1f}" fill="#ffffff" stroke="#94a3b8" stroke-width="1.4" rx="4"/>')
        for r in range(4):
            for c in range(4):
                out.append(f'  <rect x="{c*cell+1:.1f}" y="{r*cell+1:.1f}" width="{cell-2:.1f}" height="{cell-2:.1f}" fill="{colors[r][c]}" rx="2"/>')
        out.append('</g>')
        return "\n".join(out)

    c_pair = [
        ["#dc2626", "#ef4444", "#fca5a5", "#3b82f6"],
        ["#ef4444", "#f87171", "#fecaca", "#93c5fd"],
        ["#93c5fd", "#fca5a5", "#ef4444", "#dc2626"],
        ["#2563eb", "#60a5fa", "#fca5a5", "#f87171"],
    ]
    c_cell = [
        ["#3b82f6", "#f87171", "#93c5fd", "#ef4444"],
        ["#ef4444", "#2563eb", "#fca5a5", "#60a5fa"],
        ["#fca5a5", "#60a5fa", "#dc2626", "#93c5fd"],
        ["#93c5fd", "#dc2626", "#3b82f6", "#fca5a5"],
    ]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="'Liberation Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif">
  <defs>
    <style>
      .bg {{ fill: #ffffff; }}
      .panel-card {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.8; rx: 12; }}
      .hdr-1 {{ fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.6; }}
      .hdr-2 {{ fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.6; }}
      .hdr-3 {{ fill: #fff7ed; stroke: #fdba74; stroke-width: 1.6; }}
      .hdr-4 {{ fill: #ecfdf5; stroke: #6ee7b7; stroke-width: 1.6; }}
      .hdr-5 {{ fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.6; }}
      .title-text {{ font-size: 21px; font-weight: 700; fill: #0f172a; }}
      .desc-text {{ font-size: 18px; font-weight: 500; fill: #475569; }}
      .pill-text {{ font-size: 18px; font-weight: 700; }}
      .axis-label {{ font-size: 18px; font-weight: 600; fill: #334155; }}
      .small-label {{ font-size: 18px; font-weight: 500; fill: #334155; }}
      .rho-box {{ fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.5; rx: 8; }}
      .rho-top {{ font-size: 18px; font-weight: 600; fill: #475569; }}
      .rho-bot {{ font-size: 18.5px; font-weight: 700; fill: #0f172a; }}
      .anova-label {{ font-size: 18px; font-weight: 600; fill: #334155; }}
      .anova-pct {{ font-size: 18.5px; font-weight: 700; fill: #ffffff; }}
      .anova-pct-above {{ font-size: 18.5px; font-weight: 700; fill: #5b21b6; }}
      .anova-pct-above-2 {{ font-size: 18.5px; font-weight: 700; fill: #1d4ed8; }}
    </style>
    <linearGradient id="cellNoiseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="30%" stop-color="#7c3aed"/>
      <stop offset="54%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <marker id="arr-b" markerWidth="11" markerHeight="9" refX="9" refY="4.5" orient="auto"><path d="M0,0.5 L9.5,4.5 L0,8.5 Z" fill="#2563eb"/></marker>
    <marker id="arr-o" markerWidth="11" markerHeight="9" refX="9" refY="4.5" orient="auto"><path d="M0,0.5 L9.5,4.5 L0,8.5 Z" fill="#ea580c"/></marker>
    <marker id="arr-g" markerWidth="11" markerHeight="9" refX="9" refY="4.5" orient="auto"><path d="M0,0.5 L9.5,4.5 L0,8.5 Z" fill="#059669"/></marker>
    <marker id="arr-p" markerWidth="11" markerHeight="9" refX="9" refY="4.5" orient="auto"><path d="M0,0.5 L9.5,4.5 L0,8.5 Z" fill="#6d28d9"/></marker>
    <marker id="arr-s" markerWidth="11" markerHeight="9" refX="9" refY="4.5" orient="auto"><path d="M0,0.5 L9.5,4.5 L0,8.5 Z" fill="#475569"/></marker>
  </defs>
  <rect width="{W}" height="{H}" class="bg"/>

  <!-- ================= ROW 1: RAW NON-ADDITIVITY ================= -->
  <g transform="translate(8, {ys[0]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,48 L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},48 Z" class="hdr-1"/>
    <text x="18" y="31" class="title-text">1. Raw non-additivity</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Raw correlation across all double mutants</text>

    <!-- Left diagram: scatter plot -->
    <g transform="translate(64, 68)">
      <rect x="0" y="0" width="218" height="196" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" rx="5"/>
      <line x1="16" y1="180" x2="202" y2="16" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="6,5"/>
      <line x1="0" y1="196" x2="218" y2="196" stroke="#475569" stroke-width="1.8"/>
      <line x1="0" y1="0" x2="0" y2="196" stroke="#475569" stroke-width="1.8"/>
      <!-- Domain 1 (blue) -->
      <circle cx="30" cy="152" r="4.5" fill="#3b82f6"/><circle cx="52" cy="172" r="4.5" fill="#3b82f6"/>
      <circle cx="68" cy="122" r="4.5" fill="#3b82f6"/><circle cx="90" cy="144" r="4.5" fill="#3b82f6"/>
      <circle cx="114" cy="96" r="4.5" fill="#3b82f6"/><circle cx="140" cy="68" r="4.5" fill="#3b82f6"/>
      <circle cx="166" cy="48" r="4.5" fill="#3b82f6"/><circle cx="192" cy="30" r="4.5" fill="#3b82f6"/>
      <!-- Domain 2 (amber) -->
      <circle cx="42" cy="164" r="4.5" fill="#f59e0b"/><circle cx="64" cy="138" r="4.5" fill="#f59e0b"/>
      <circle cx="88" cy="112" r="4.5" fill="#f59e0b"/><circle cx="122" cy="118" r="4.5" fill="#f59e0b"/>
      <circle cx="152" cy="84" r="4.5" fill="#f59e0b"/><circle cx="182" cy="54" r="4.5" fill="#f59e0b"/>
      <!-- Domain M (teal) -->
      <circle cx="46" cy="130" r="4.5" fill="#10b981"/><circle cx="102" cy="80" r="4.5" fill="#10b981"/>
      <circle cx="130" cy="100" r="4.5" fill="#10b981"/><circle cx="174" cy="70" r="4.5" fill="#10b981"/>
      <!-- Compact legend inside scatter -->
      <rect x="10" y="10" width="112" height="68" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1.1" rx="4"/>
      <circle cx="22" cy="24" r="4.5" fill="#3b82f6"/><text x="34" y="30" class="small-label">Dom. 1</text>
      <circle cx="22" cy="45" r="4.5" fill="#f59e0b"/><text x="34" y="51" class="small-label">Dom. 2</text>
      <circle cx="22" cy="66" r="4.5" fill="#10b981"/><text x="34" y="72" class="small-label">Dom. M</text>
      <text x="109" y="224" text-anchor="middle" class="axis-label">Predicted δΔΔG</text>
      <text x="-38" y="98" text-anchor="middle" transform="rotate(-90 -38 98)" class="axis-label">Observed δΔΔG</text>
    </g>

    <!-- Right explanation & ANOVA -->
    <rect x="330" y="68" width="454" height="44" rx="7" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="557" y="96" text-anchor="middle" class="pill-text" fill="#0f172a">δΔΔG = ΔΔG(AB) − ΔΔG(A) − ΔΔG(B)</text>

    <rect x="330" y="128" width="454" height="72" class="rho-box"/>
    <text x="557" y="156" text-anchor="middle" class="rho-top">Pool all double mutants, then:</text>
    <text x="557" y="184" text-anchor="middle" class="rho-bot">Spearman's ρ (prediction vs label)</text>

    {_anova_bar_5row(330, 260, 454, 1)}
  </g>

  <!-- ================= ROW 2: FLOOR-CORRECTED EPISTASIS ================= -->
  <g transform="translate(8, {ys[1]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,48 L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},48 Z" class="hdr-2"/>
    <text x="18" y="31" class="title-text" fill="#1d4ed8">2. Floor-corrected epistasis</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Remove global ΔG<tspan dy="4" font-size="14">add</tspan><tspan dy="-4" dx="6">assay-floor trend</tspan></text>

    <!-- Left diagram: global curve -> arrow -> flattened residuals -->
    <g transform="translate(46, 66)">
      <text x="-22" y="18" text-anchor="start" class="axis-label">Global E[δΔΔG|ΔG<tspan dy="4" font-size="14">add</tspan><tspan dy="-4">]</tspan></text>
      <rect x="0" y="28" width="172" height="164" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" rx="5"/>
      <line x1="0" y1="192" x2="172" y2="192" stroke="#475569" stroke-width="1.6"/>
      <line x1="0" y1="28" x2="0" y2="192" stroke="#475569" stroke-width="1.6"/>
      <line x1="0" y1="164" x2="172" y2="164" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5,4"/>
      <path d="M 10,56 Q 68,144 162,162" fill="none" stroke="#0f172a" stroke-width="2.6"/>
      <!-- Vertical residual bars & dots -->
      <line x1="26" y1="78" x2="26" y2="46" stroke="#2563eb" stroke-width="2.0"/><circle cx="26" cy="46" r="4.2" fill="#dc2626"/>
      <line x1="50" y1="108" x2="50" y2="136" stroke="#2563eb" stroke-width="2.0"/><circle cx="50" cy="136" r="4.2" fill="#2563eb"/>
      <line x1="78" y1="133" x2="78" y2="100" stroke="#2563eb" stroke-width="2.0"/><circle cx="78" cy="100" r="4.2" fill="#dc2626"/>
      <line x1="106" y1="148" x2="106" y2="174" stroke="#2563eb" stroke-width="2.0"/><circle cx="106" cy="174" r="4.2" fill="#2563eb"/>
      <line x1="136" y1="158" x2="136" y2="128" stroke="#2563eb" stroke-width="2.0"/><circle cx="136" cy="128" r="4.2" fill="#dc2626"/>
      <text x="86" y="218" text-anchor="middle" class="axis-label">Additive ΔG<tspan dy="4" font-size="14">add</tspan></text>

      <!-- Arrow to flattened residuals -->
      <line x1="178" y1="110" x2="210" y2="110" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arr-b)"/>

      <!-- Flattened residuals -->
      <g transform="translate(216, 0)">
        <text x="74" y="18" text-anchor="middle" class="axis-label">Flattened r</text>
        <rect x="0" y="28" width="148" height="164" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" rx="5"/>
        <line x1="6" y1="110" x2="142" y2="110" stroke="#0f172a" stroke-width="2.0"/>
        <line x1="22" y1="110" x2="22" y2="74" stroke="#2563eb" stroke-width="2.2"/><circle cx="22" cy="74" r="4.4" fill="#dc2626"/>
        <line x1="48" y1="110" x2="48" y2="142" stroke="#2563eb" stroke-width="2.2"/><circle cx="48" cy="142" r="4.4" fill="#2563eb"/>
        <line x1="74" y1="110" x2="74" y2="72" stroke="#2563eb" stroke-width="2.2"/><circle cx="74" cy="72" r="4.4" fill="#dc2626"/>
        <line x1="100" y1="110" x2="100" y2="140" stroke="#2563eb" stroke-width="2.2"/><circle cx="100" cy="140" r="4.4" fill="#2563eb"/>
        <line x1="126" y1="110" x2="126" y2="78" stroke="#2563eb" stroke-width="2.2"/><circle cx="126" cy="78" r="4.4" fill="#dc2626"/>
        <text x="74" y="218" text-anchor="middle" class="axis-label">r = δΔΔG − E[·]</text>
      </g>
    </g>

    <!-- Right explanation & ANOVA -->
    <rect x="434" y="68" width="350" height="44" rx="7" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
    <text x="609" y="96" text-anchor="middle" class="pill-text" fill="#1d4ed8">Floor-corrected residuals r</text>

    <rect x="434" y="128" width="350" height="72" class="rho-box"/>
    <text x="609" y="156" text-anchor="middle" class="rho-top">Pool all residuals, then:</text>
    <text x="609" y="184" text-anchor="middle" class="rho-bot">Spearman's ρ (r' vs r)</text>

    {_anova_bar_5row(434, 260, 350, 2)}
  </g>

  <!-- ================= ROW 3: SITE-PAIR LEVEL ================= -->
  <g transform="translate(8, {ys[2]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,48 L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},48 Z" class="hdr-3"/>
    <text x="18" y="31" class="title-text" fill="#c2410c">3. Site-pair level (coarsest)</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Average magnitude and sign per site pair</text>

    <!-- Left diagram: site-pair matrix -> mean per pair -->
    <g transform="translate(48, 72)">
      <text x="64" y="14" text-anchor="middle" class="axis-label">site j</text>
      <text x="-18" y="90" text-anchor="middle" transform="rotate(-90 -18 90)" class="axis-label">site i</text>
      {_mat4(6, 26, 30, c_pair)}
      <text x="66" y="176" text-anchor="middle" class="small-label">site-pair matrix</text>

      <line x1="142" y1="86" x2="180" y2="86" stroke="#ea580c" stroke-width="2.5" marker-end="url(#arr-o)"/>

      <!-- Mean of each site-pair matrix -->
      <g transform="translate(190, 12)">
        <rect x="0" y="0" width="166" height="174" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5" rx="7"/>
        <text x="83" y="26" text-anchor="middle" class="pill-text" fill="#c2410c">Pair means</text>
        <rect x="18" y="42" width="44" height="32" rx="5" fill="#dc2626"/><text x="40" y="64" text-anchor="middle" class="anova-pct">m<tspan dy="4" font-size="14">1</tspan></text>
        <text x="74" y="64" class="small-label">pair 1</text>
        <rect x="18" y="84" width="44" height="32" rx="5" fill="#3b82f6"/><text x="40" y="106" text-anchor="middle" class="anova-pct">m<tspan dy="4" font-size="14">2</tspan></text>
        <text x="74" y="106" class="small-label">pair 2</text>
        <rect x="18" y="128" width="44" height="32" rx="5" fill="#f97316"/><text x="40" y="150" text-anchor="middle" class="anova-pct">m<tspan dy="4" font-size="14">N</tspan></text>
        <text x="74" y="150" class="small-label">pair N</text>
      </g>
    </g>

    <!-- Right explanation & ANOVA -->
    <rect x="434" y="68" width="350" height="44" rx="7" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5"/>
    <text x="609" y="96" text-anchor="middle" class="pill-text" fill="#c2410c">Mean residual μ<tspan dy="4" font-size="14">p</tspan><tspan dy="-4" dx="6">per site pair</tspan></text>

    <rect x="434" y="128" width="350" height="72" class="rho-box"/>
    <text x="609" y="156" text-anchor="middle" class="rho-top">Pool all site pairs, then:</text>
    <text x="609" y="184" text-anchor="middle" class="rho-bot">Spearman's ρ (μ'<tspan dy="4" font-size="14">p</tspan><tspan dy="-4" dx="6">vs μ</tspan><tspan dy="4" font-size="14">p</tspan><tspan dy="-4">)</tspan></text>

    {_anova_bar_5row(434, 260, 350, 3)}
  </g>

  <!-- ================= ROW 4: PARTNER LEVEL ================= -->
  <g transform="translate(8, {ys[3]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,48 L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},48 Z" class="hdr-4"/>
    <text x="18" y="31" class="title-text" fill="#047857">4. Partner level</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Average offset caused by partner identity</text>

    <!-- Left diagram: column slices -> partner offsets -->
    <g transform="translate(38, 72)">
      <!-- 4 separated column strips -->
      <text x="62" y="14" text-anchor="middle" class="axis-label">Partner slices</text>
      <g transform="translate(4, 26)">
        <rect x="0" y="0" width="22" height="122" fill="#ffffff" stroke="#059669" stroke-width="1.3" rx="3"/>
        <rect x="2" y="2" width="18" height="28" fill="#dc2626"/><rect x="2" y="32" width="18" height="28" fill="#ef4444"/>
        <rect x="2" y="62" width="18" height="28" fill="#f87171"/><rect x="2" y="92" width="18" height="28" fill="#fca5a5"/>

        <rect x="32" y="0" width="22" height="122" fill="#ffffff" stroke="#059669" stroke-width="1.3" rx="3"/>
        <rect x="34" y="2" width="18" height="28" fill="#fca5a5"/><rect x="34" y="32" width="18" height="28" fill="#93c5fd"/>
        <rect x="34" y="62" width="18" height="28" fill="#fca5a5"/><rect x="34" y="92" width="18" height="28" fill="#93c5fd"/>

        <rect x="64" y="0" width="22" height="122" fill="#ffffff" stroke="#059669" stroke-width="1.3" rx="3"/>
        <rect x="66" y="2" width="18" height="28" fill="#ef4444"/><rect x="66" y="32" width="18" height="28" fill="#f87171"/>
        <rect x="66" y="62" width="18" height="28" fill="#dc2626"/><rect x="66" y="92" width="18" height="28" fill="#fca5a5"/>

        <rect x="96" y="0" width="22" height="122" fill="#ffffff" stroke="#059669" stroke-width="1.3" rx="3"/>
        <rect x="98" y="2" width="18" height="28" fill="#2563eb"/><rect x="98" y="32" width="18" height="28" fill="#3b82f6"/>
        <rect x="98" y="62" width="18" height="28" fill="#60a5fa"/><rect x="98" y="92" width="18" height="28" fill="#93c5fd"/>
      </g>
      <text x="62" y="176" text-anchor="middle" class="small-label">rows &amp; cols</text>

      <line x1="134" y1="86" x2="170" y2="86" stroke="#059669" stroke-width="2.5" marker-end="url(#arr-g)"/>

      <!-- Lollipop offset plot -->
      <g transform="translate(180, 12)">
        <rect x="0" y="0" width="188" height="164" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5" rx="6"/>
        <line x1="10" y1="84" x2="178" y2="84" stroke="#475569" stroke-width="1.5" stroke-dasharray="5,4"/>
        <line x1="34" y1="84" x2="34" y2="30" stroke="#dc2626" stroke-width="3.0"/><rect x="24" y="22" width="20" height="18" fill="#dc2626" rx="3"/>
        <line x1="74" y1="84" x2="74" y2="74" stroke="#64748b" stroke-width="3.0"/><rect x="64" y="66" width="20" height="18" fill="#cbd5e1" rx="3"/>
        <line x1="114" y1="84" x2="114" y2="42" stroke="#ef4444" stroke-width="3.0"/><rect x="104" y="34" width="20" height="18" fill="#ef4444" rx="3"/>
        <line x1="154" y1="84" x2="154" y2="128" stroke="#2563eb" stroke-width="3.0"/><rect x="144" y="120" width="20" height="18" fill="#2563eb" rx="3"/>
        <text x="34" y="156" text-anchor="middle" class="small-label">b₁</text>
        <text x="74" y="156" text-anchor="middle" class="small-label">b₂</text>
        <text x="114" y="156" text-anchor="middle" class="small-label">b₃</text>
        <text x="154" y="156" text-anchor="middle" class="small-label">b₄</text>
        <text x="94" y="190" text-anchor="middle" class="axis-label">Partner offsets</text>
      </g>
    </g>

    <!-- Right explanation & ANOVA -->
    <rect x="434" y="68" width="350" height="44" rx="7" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
    <text x="609" y="96" text-anchor="middle" class="pill-text" fill="#047857">Row/col main effects (α<tspan dy="4" font-size="14">a</tspan><tspan dy="-4">, β</tspan><tspan dy="4" font-size="14">b</tspan><tspan dy="-4">)</tspan></text>

    <rect x="434" y="128" width="350" height="72" class="rho-box"/>
    <text x="609" y="156" text-anchor="middle" class="rho-top">Pool all partner offsets, then:</text>
    <text x="609" y="184" text-anchor="middle" class="rho-bot">Spearman's ρ (offset' vs offset)</text>

    {_anova_bar_5row(434, 260, 350, 4)}
  </g>

  <!-- ================= ROW 5: MUTANT INTERACTION LEVEL ================= -->
  <g transform="translate(8, {ys[4]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,48 L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},48 Z" class="hdr-5"/>
    <text x="18" y="31" class="title-text" fill="#6d28d9">5. Mutant interaction level (finest)</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Isolate mutant-pair-specific effects</text>

    <!-- Left diagram: double-centered matrix -> pooled cells -->
    <g transform="translate(46, 72)">
      <text x="66" y="14" text-anchor="middle" class="axis-label">Row/col mean=0</text>
      {_mat4(6, 26, 30, c_cell)}
      <text x="66" y="176" text-anchor="middle" class="small-label">double-centered</text>

      <line x1="142" y1="86" x2="180" y2="86" stroke="#6d28d9" stroke-width="2.5" marker-end="url(#arr-p)"/>

      <!-- Pooled interaction cells -->
      <g transform="translate(190, 14)">
        <rect x="0" y="0" width="174" height="170" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.5" rx="7"/>
        <text x="87" y="28" text-anchor="middle" class="pill-text" fill="#6d28d9">All mutant pairs</text>
        <rect x="24" y="48" width="26" height="26" rx="4" fill="#3b82f6" stroke="#1e3a8a" stroke-width="1.2" transform="rotate(-8 37 61)"/>
        <rect x="64" y="44" width="26" height="26" rx="4" fill="#ef4444" stroke="#7f1d1d" stroke-width="1.2" transform="rotate(7 77 57)"/>
        <rect x="108" y="50" width="26" height="26" rx="4" fill="#93c5fd" stroke="#1e3a8a" stroke-width="1.2" transform="rotate(-5 121 63)"/>
        <rect x="34" y="92" width="26" height="26" rx="4" fill="#fca5a5" stroke="#7f1d1d" stroke-width="1.2" transform="rotate(6 47 105)"/>
        <rect x="78" y="88" width="26" height="26" rx="4" fill="#2563eb" stroke="#1e3a8a" stroke-width="1.2" transform="rotate(-9 91 101)"/>
        <rect x="122" y="94" width="26" height="26" rx="4" fill="#dc2626" stroke="#7f1d1d" stroke-width="1.2" transform="rotate(5 135 107)"/>
        <text x="87" y="154" text-anchor="middle" class="small-label">specific cells e<tspan dy="4" font-size="14">ij</tspan></text>
      </g>
    </g>

    <!-- Right explanation & ANOVA -->
    <rect x="434" y="68" width="350" height="44" rx="7" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.5"/>
    <text x="609" y="96" text-anchor="middle" class="pill-text" fill="#6d28d9">Double-centered residuals e<tspan dy="4" font-size="14">ij</tspan></text>

    <rect x="434" y="128" width="350" height="72" class="rho-box"/>
    <text x="609" y="156" text-anchor="middle" class="rho-top">Pool all interaction cells, then:</text>
    <text x="609" y="184" text-anchor="middle" class="rho-bot">Spearman's ρ (e'<tspan dy="4" font-size="14">ij</tspan><tspan dy="-4" dx="6">vs e</tspan><tspan dy="4" font-size="14">ij</tspan><tspan dy="-4">)</tspan></text>

    {_anova_bar_5row(434, 260, 350, 5)}
  </g>

  <!-- ================= VERTICAL CASCADE ARROWS BETWEEN CARDS ================= -->
  <line x1="410" y1="{ys[0]+ch}" x2="410" y2="{ys[1]-2}" stroke="#475569" stroke-width="2.8" marker-end="url(#arr-s)"/>
  <line x1="410" y1="{ys[1]+ch}" x2="410" y2="{ys[2]-2}" stroke="#2563eb" stroke-width="2.8" marker-end="url(#arr-b)"/>
  <line x1="410" y1="{ys[2]+ch}" x2="410" y2="{ys[3]-2}" stroke="#ea580c" stroke-width="2.8" marker-end="url(#arr-o)"/>
  <line x1="410" y1="{ys[3]+ch}" x2="410" y2="{ys[4]-2}" stroke="#059669" stroke-width="2.8" marker-end="url(#arr-g)"/>
</svg>
'''
    return svg


def _anova_bar_unified(x: float, y: float, w: float, active_level: int) -> str:
    """Render full-opacity Level-1 / selective-opacity Level-2..5 ANOVA bar (w=292, >=18.5px labels)."""
    w1 = w * 0.53487
    w2 = w * 0.21864
    w3 = w * 0.17413
    w4 = w - w1 - w2 - w3
    h = 30.0
    # Match original epistasis_levels_5panel_anova.svg opacities:
    # Level 1 shows ALL 4 bars at 100% opacity; Level 2 highlights 2+3+4; Levels 3,4,5 highlight their slice.
    op1 = "1.0" if active_level == 1 else "0.35"
    op2 = "1.0" if active_level in (1, 2, 3) else "0.35"
    op3 = "1.0" if active_level in (1, 2, 4) else "0.35"
    op4 = "1.0" if active_level in (1, 2, 5) else "0.35"
    st1 = "#1d4ed8" if op1 == "1.0" else "#cbd5e1"
    st2 = "#c2410c" if op2 == "1.0" else "#cbd5e1"
    st3 = "#047857" if op3 == "1.0" else "#cbd5e1"
    st4 = "#5b21b6" if op4 == "1.0" else "#cbd5e1"

    parts = [
        f'<g transform="translate({x:.1f}, {y:.1f})">',
        '  <text x="0" y="-12" class="anova-label">Variance explained:</text>',
        f'  <rect x="0" y="0" width="{w1:.1f}" height="{h:.1f}" fill="#2563eb" opacity="{op1}" stroke="{st1}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1:.1f}" y="0" width="{w2:.1f}" height="{h:.1f}" fill="#ea580c" opacity="{op2}" stroke="{st2}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2:.1f}" y="0" width="{w3:.1f}" height="{h:.1f}" fill="#059669" opacity="{op3}" stroke="{st3}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2+w3:.1f}" y="0" width="{w4:.1f}" height="{h:.1f}" fill="url(#cellNoiseGrad)" opacity="{op4}" stroke="{st4}" stroke-width="1.2" rx="3"/>',
    ]
    if active_level == 1:
        parts.append(f'  <text x="{w1/2:.1f}" y="21.5" text-anchor="middle" class="anova-pct">53.5%</text>')
    elif active_level == 2:
        parts.append(f'  <text x="{w:.1f}" y="-12" text-anchor="end" class="anova-pct-above-2">46.5%</text>')
    elif active_level == 3:
        parts.append(f'  <text x="{w1 + w2/2:.1f}" y="21.5" text-anchor="middle" font-size="18.3" font-weight="700" fill="#ffffff">21.9%</text>')
    elif active_level == 4:
        parts.append(f'  <text x="{w1 + w2 + w3/2:.1f}" y="-12" text-anchor="middle" class="anova-pct-above-4">17.4%</text>')
    elif active_level == 5:
        parts.append(f'  <text x="{w:.1f}" y="-12" text-anchor="end" class="anova-pct-above">7.2%</text>')
    parts.append('</g>')
    return "\n".join(parts)


def make_epistasis_levels_unified_5row() -> str:
    """Generate unified 5-row cards (1265 x 1767) combining left bar-graph slot + right full-detail schematic.

    100 SVG px = 1.00 inch on the 18.6 x 18.6 in Figure 2 canvas (1 SVG px = 0.2743 apparent pt at 180 mm print width).
    All text is >= 18.5 px (>= 5.07 apparent pt), and 100% of visual elements from epistasis_levels_5panel_anova.svg
    are preserved without simplification.
    """
    W, H = 1348, 1767
    cx, cw, ch, hh = 4, 1340, 320, 44
    ys = [6, 352, 698, 1044, 1390]

    # Exact 33 scatter points from Panel 1 (scaled 224/192 to 224x224 square box)
    s1 = 224.0 / 192.0
    dom1_pts = [(26, 148), (42, 172), (54, 118), (68, 146), (78, 94), (92, 128), (104, 68), (118, 102), (132, 48), (148, 76), (164, 34)]
    dom2_pts = [(34, 164), (48, 136), (62, 158), (72, 108), (86, 138), (98, 82), (112, 114), (124, 62), (140, 88), (154, 40), (172, 52)]
    domM_pts = [(38, 128), (56, 150), (64, 100), (82, 122), (90, 74), (106, 96), (116, 54), (130, 78), (144, 34), (160, 60), (176, 24)]
    p1_dots = []
    for px, py in dom1_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#3b82f6" opacity="0.88"/>')
    for px, py in dom2_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#f59e0b" opacity="0.88"/>')
    for px, py in domM_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#10b981" opacity="0.88"/>')
    p1_dots_svg = "\n".join(p1_dots)

    # Exact global curve polyline and 10 curve-anchored colored residual sticks from Panel 2 (scaled 164/184)
    s2 = 164.0 / 184.0
    raw_poly = [
        (16, 38.00), (20, 42.53), (24, 47.00), (28, 51.40), (32, 55.72), (36, 59.96),
        (42, 66.16), (48, 72.16), (52, 76.09), (56, 79.94), (62, 85.59), (70, 92.81),
        (76, 97.99), (82, 103.02), (88, 107.88), (92, 110.97), (96, 114.12), (102, 118.32),
        (108, 122.48), (116, 127.67), (122, 131.33), (128, 134.81), (136, 139.09), (142, 141.82),
        (148, 144.36), (154, 146.78), (160, 149.02), (164, 150.33), (168, 151.42),
    ]
    poly_str = " ".join(f"{px*s2:.2f},{py*s2:.2f}" for px, py in raw_poly)
    raw_sticks = [
        (24, 47.00, -18.0, "#dc2626"),
        (42, 66.16, +16.0, "#2563eb"),
        (52, 76.09, +7.0, "#2563eb"),
        (62, 85.59, -22.0, "#dc2626"),
        (82, 103.02, +18.0, "#2563eb"),
        (92, 110.97, -7.0, "#dc2626"),
        (102, 118.32, -16.0, "#dc2626"),
        (122, 131.33, +20.0, "#2563eb"),
        (142, 141.82, -14.0, "#dc2626"),
        (160, 149.02, +14.0, "#2563eb"),
    ]
    g_sticks, f_sticks = [], []
    sx_f = 166.0 / 184.0
    y0_f = 68.0
    for x0, yc, dy, col in raw_sticks:
        gx, gy1, gy2 = x0 * s2, yc * s2, (yc + dy) * s2
        g_sticks.append(f'      <line x1="{gx:.2f}" y1="{gy1:.2f}" x2="{gx:.2f}" y2="{gy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        g_sticks.append(f'      <circle cx="{gx:.2f}" cy="{gy2:.2f}" r="3.4" fill="{col}"/>')
        fx, fy2 = 10.0 + x0 * sx_f, y0_f + dy * 1.05
        f_sticks.append(f'        <line x1="{fx:.2f}" y1="{y0_f:.2f}" x2="{fx:.2f}" y2="{fy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        f_sticks.append(f'        <circle cx="{fx:.2f}" cy="{fy2:.2f}" r="3.4" fill="{col}"/>')
    g_sticks_svg = "\n".join(g_sticks)
    f_sticks_svg = "\n".join(f_sticks)

    # Exact Panel 3 4x4 non-symmetric red-white-blue square matrix colors
    p3_mat = [
        ["#dc2626", "#fca5a5", "#f87171", "#f8fafc"],
        ["#ef4444", "#1d4ed8", "#fca5a5", "#bfdbfe"],
        ["#f87171", "#1e40af", "#ef4444", "#3b82f6"],
        ["#fca5a5", "#f87171", "#f8fafc", "#93c5fd"],
    ]
    p3_cells = []
    for r in range(4):
        for c in range(4):
            col = p3_mat[r][c]
            st = ' stroke="#cbd5e1" stroke-width="0.7"' if col == "#f8fafc" else ""
            p3_cells.append(f'          <rect x="{c*21}" y="{r*21}" width="19" height="19" fill="{col}"{st}/>')
    p3_cells_svg = "\n".join(p3_cells)

    # Exact Panel 5 double-centered 4x4 square matrix colors (21x21 cells, pitch 24 -> 99x99 outer frame)
    p5_mat = [
        ["#ef4444", "#fca5a5", "#93c5fd", "#3b82f6"],
        ["#fca5a5", "#3b82f6", "#ef4444", "#93c5fd"],
        ["#93c5fd", "#3b82f6", "#fca5a5", "#ef4444"],
        ["#3b82f6", "#ef4444", "#3b82f6", "#fca5a5"],
    ]
    p5_cells_big, p5_cells_small = [], []
    for r in range(4):
        for c in range(4):
            col = p5_mat[r][c]
            p5_cells_big.append(f'          <rect x="{c*24}" y="{r*24}" width="21" height="21" fill="{col}"/>')
            p5_cells_small.append(f'          <rect x="{c*18}" y="{r*18}" width="16" height="16" fill="{col}"/>')
    p5_cells_big_svg = "\n".join(p5_cells_big)
    p5_cells_small_svg = "\n".join(p5_cells_small)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="'Liberation Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif">
  <defs>
    <style>
      .bg {{ fill: #ffffff; }}
      .panel-card {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.8; rx: 12; }}
      .hdr-1 {{ fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.6; }}
      .hdr-2 {{ fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.6; }}
      .hdr-3 {{ fill: #fff7ed; stroke: #fdba74; stroke-width: 1.6; }}
      .hdr-4 {{ fill: #ecfdf5; stroke: #6ee7b7; stroke-width: 1.6; }}
      .hdr-5 {{ fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.6; }}
      .title-text {{ font-size: 22.0px; font-weight: 700; fill: #0f172a; }}
      .desc-text {{ font-size: 19.5px; font-weight: 500; fill: #475569; }}
      .step-box {{ rx: 7; stroke-width: 1.5; }}
      .step-title {{ font-size: 19.5px; font-weight: 700; }}
      .box-title {{ font-size: 19.5px; font-weight: 700; fill: #1e293b; }}
      .axis-label {{ font-size: 19.5px; font-weight: 600; fill: #334155; }}
      .small-label {{ font-size: 19.5px; font-weight: 500; fill: #334155; }}
      .formula-text {{ font-size: 19.5px; font-weight: 600; fill: #0f172a; }}
      .rho-box {{ fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.5; rx: 8; }}
      .rho-top {{ font-size: 19.5px; font-weight: 600; fill: #475569; }}
      .rho-bot {{ font-size: 19.5px; font-weight: 700; fill: #0f172a; }}
      .anova-label {{ font-size: 19.5px; font-weight: 600; fill: #334155; }}
      .anova-pct {{ font-size: 19.2px; font-weight: 700; fill: #ffffff; }}
      .anova-pct-above {{ font-size: 19.5px; font-weight: 700; fill: #5b21b6; }}
      .anova-pct-above-2 {{ font-size: 19.5px; font-weight: 700; fill: #1e3a8a; }}
      .anova-pct-above-3 {{ font-size: 19.5px; font-weight: 700; fill: #c2410c; }}
      .anova-pct-above-4 {{ font-size: 19.5px; font-weight: 700; fill: #047857; }}
      .divider {{ stroke: #cbd5e1; stroke-width: 1.5; stroke-dasharray: 5,4; }}
    </style>
    <linearGradient id="cellNoiseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="30%" stop-color="#7c3aed"/>
      <stop offset="54%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" class="bg"/>

  <!-- ================= SUBFIGURE d: LEVEL 1 (RAW NON-ADDITIVITY) ================= -->
  <g transform="translate({cx}, {ys[0]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-1"/>
    <text x="18" y="30" class="title-text">Raw non-additivity</text>
    <text x="{cw-18}" y="30" text-anchor="end" class="desc-text">Raw correlation across double mutants</text>
    <!-- Stepped divider between the vertically stacked legends: encloses bar legend with bar plot, Domain legend with scatter -->
    <path d="M 668,54 L 668,142 L 548,142 L 548,310" fill="none" class="divider"/>

    <!-- Compact Domain legend stacked below bar legend (overlapping in x) and hugging the scatter plot -->
    <g transform="translate(570, 174)">
      <rect x="0" y="0" width="112" height="72" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="5"/>
      <circle cx="14" cy="17" r="3.6" fill="#3b82f6"/><text x="25" y="22" font-size="15.5" font-weight="500" fill="#334155">Domain 1</text>
      <circle cx="14" cy="37" r="3.6" fill="#f59e0b"/><text x="25" y="42" font-size="15.5" font-weight="500" fill="#334155">Domain 2</text>
      <circle cx="14" cy="57" r="3.6" fill="#10b981"/><text x="25" y="62" font-size="15.5" font-weight="500" fill="#334155">Domain M</text>
    </g>

    <!-- Square scatter plot (224 x 224) -->
    <g transform="translate(744, 56)">
      <rect x="0" y="0" width="224" height="224" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" rx="5"/>
      <line x1="16" y1="208" x2="208" y2="16" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>
      <line x1="0" y1="224" x2="224" y2="224" stroke="#475569" stroke-width="1.8"/>
      <line x1="0" y1="0" x2="0" y2="224" stroke="#475569" stroke-width="1.8"/>
{p1_dots_svg}
      <text x="112" y="251" text-anchor="middle" class="axis-label">Predicted δΔΔG</text>
      <text x="-112" y="-16" transform="rotate(-90)" text-anchor="middle" class="axis-label">Observed δΔΔG</text>
    </g>

    <g transform="translate(34, 0)">
    <!-- Formula + Spearman + ANOVA on right (x=994, w=292, cx=1140) -->
    <text x="1140" y="80" text-anchor="middle" class="axis-label">Raw departure from additivity</text>
    <text x="1140" y="106" text-anchor="middle" class="formula-text">δΔΔG = ΔΔG<tspan dy="4" font-size="14">AB</tspan><tspan dy="-4" dx="5">− (ΔΔG</tspan><tspan dy="4" font-size="14">A</tspan><tspan dy="-4" dx="5">+ ΔΔG</tspan><tspan dy="4" font-size="14">B</tspan><tspan dy="-4">)</tspan></text>

    <g transform="translate(994, 138)">
      <rect x="0" y="0" width="292" height="68" class="rho-box"/>
      <text x="146" y="27" text-anchor="middle" class="rho-top">Pool all data, then:</text>
      <text x="146" y="52" text-anchor="middle" class="rho-bot">Spearman's ρ (pred. vs label)</text>
    </g>
    {_anova_bar_unified(994, 264, 292, 1)}
    </g>
  </g>

  <!-- ================= SUBFIGURE e: LEVEL 2 (FLOOR-CORRECTED EPISTASIS) ================= -->
  <g transform="translate({cx}, {ys[1]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-2"/>
    <text x="18" y="30" class="title-text" fill="#1d4ed8">Floor-corrected epistasis</text>
    <text x="{cw-18}" y="30" text-anchor="end" class="desc-text">Correction for assay floor distortion</text>
    <line x1="534" y1="54" x2="534" y2="310" class="divider"/>

    <g transform="translate(34, 0)">
    <!-- Square Global curve box (164 x 164, center y=158) with exact curve-anchored colored sticks -->
    <g transform="translate(546, 76)">
      <text x="82" y="-12" text-anchor="middle" class="box-title">Global E[δΔΔG | x]</text>
      <rect x="0" y="0" width="164" height="164" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="5"/>
      <line x1="0" y1="{156*s2:.1f}" x2="164" y2="{156*s2:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
      <line x1="0" y1="164" x2="164" y2="164" stroke="#475569" stroke-width="1.7"/>
      <line x1="0" y1="0" x2="0" y2="164" stroke="#475569" stroke-width="1.7"/>
{g_sticks_svg}
      <polyline points="{poly_str}" fill="none" stroke="#1e293b" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="82" y="185" text-anchor="middle" font-size="15.8" font-weight="600" fill="#334155">ΔG<tspan dy="3" font-size="12.0">add</tspan><tspan dy="-3" dx="4">(meas.)</tspan></text>
      <text x="82" y="206" text-anchor="middle" font-size="15.8" font-weight="600" fill="#334155">ΣΔΔG' (pred.)</text>
      <text x="-82" y="-14" transform="rotate(-90)" text-anchor="middle" class="axis-label">δΔΔG</text>
    </g>

    <!-- Rightward blue arrow from Global curve to Flattened residuals (y=158) -->
    <line x1="716" y1="158" x2="752" y2="158" stroke="#1d4ed8" stroke-width="2.4"/>
    <polygon points="749,153 759,158 749,163" fill="#1d4ed8"/>

    <!-- Flattened residuals (r, r') box (186 x 136, center y=158) -->
    <g transform="translate(764, 90)">
      <text x="93" y="-12" text-anchor="middle" class="box-title" fill="#1e3a8a">Flattened residuals (r, r')</text>
      <rect x="0" y="0" width="186" height="136" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" rx="5"/>
      <line x1="0" y1="136" x2="186" y2="136" stroke="#475569" stroke-width="1.5"/>
      <line x1="0" y1="0" x2="0" y2="136" stroke="#475569" stroke-width="1.5"/>
      <line x1="16" y1="68" x2="178" y2="68" stroke="#1e293b" stroke-width="2.1" stroke-dasharray="5,3"/>
      <text x="13" y="74" text-anchor="end" class="small-label" font-weight="700">0</text>
{f_sticks_svg}
    </g>

    <!-- Formula + Spearman + ANOVA on right (x=994, w=292, even 22px/22px/23px gaps) -->
    <rect x="994" y="66" width="292" height="58" class="step-box" fill="#eff6ff" stroke="#93c5fd"/>
    <text x="1140" y="89" text-anchor="middle" font-size="13.8" font-weight="700" fill="#1e3a8a">Meas.: r = δΔΔG − E[δΔΔG | ΔG<tspan dy="3" font-size="10.8">add</tspan><tspan dy="-3">]</tspan></text>
    <text x="1140" y="112" text-anchor="middle" font-size="13.8" font-weight="700" fill="#1e3a8a">Pred.: r' = δΔΔG' − E[δΔΔG' | ΣΔΔG']</text>

    <g transform="translate(994, 146)">
      <rect x="0" y="0" width="292" height="68" class="rho-box"/>
      <text x="146" y="27" text-anchor="middle" class="rho-top">Pool all data, then:</text>
      <text x="146" y="52" text-anchor="middle" class="rho-bot">Spearman's ρ (pred. vs label)</text>
    </g>
    {_anova_bar_unified(994, 264, 292, 2)}
    </g>
  </g>

  <!-- ================= SUBFIGURE f: LEVEL 3 (SITE-PAIR LEVEL) ================= -->
  <g transform="translate({cx}, {ys[2]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-3"/>
    <text x="18" y="30" class="title-text" fill="#c2410c">Site-pair level (coarsest)</text>
    <text x="{cw-18}" y="30" text-anchor="end" class="desc-text">Average magnitude and sign per site pair</text>
    <line x1="534" y1="54" x2="534" y2="310" class="divider"/>

    <g transform="translate(34, 0)">
    <!-- Starting point pill (panel-matched orange, spanning both sub-boxes 526..962) -->
    <g transform="translate(526, 56)">
      <rect x="0" y="0" width="436" height="36" class="step-box" fill="#fff7ed" stroke="#fdba74"/>
      <text x="218" y="24" text-anchor="middle" class="step-title" fill="#9a3412">Floor-corrected data (r, r')</text>
    </g>
    <line x1="616" y1="94" x2="616" y2="106" stroke="#475569" stroke-width="2.0"/>
    <polygon points="611.5,104 620.5,104 616,112" fill="#475569"/>

    <!-- Step 1: Stacked square 4x4 red-white-blue site-pair matrices (y=112..304) -->
    <g transform="translate(526, 112)">
      <rect x="0" y="0" width="180" height="192" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <g transform="translate(58, 60)">
        <text x="44" y="-16" text-anchor="middle" class="axis-label">site j</text>
        <text x="-10" y="48" text-anchor="end" class="axis-label">site i</text>
        <rect x="10" y="-8" width="88" height="88" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
        <rect x="5" y="-4" width="88" height="88" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1"/>
        <rect x="0" y="0" width="88" height="88" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>
        <g transform="translate(3, 3)">
{p3_cells_svg}
        </g>
      </g>
    </g>

    <!-- Arrow right to Step 2 (vertical center y=208) -->
    <line x1="708" y1="208" x2="732" y2="208" stroke="#475569" stroke-width="2.0"/>
    <polygon points="729,203.5 737,208 729,212.5" fill="#475569"/>

    <!-- Step 2: Mean of each site-pair matrix (y=112..304, right edge 962) -->
    <g transform="translate(740, 112)">
      <rect x="0" y="0" width="222" height="192" fill="#fff7ed" stroke="#fed7aa" stroke-width="1.4" rx="7"/>
      <text x="111" y="24" text-anchor="middle" class="step-title" fill="#9a3412">Mean per site pair</text>

      <!-- Pair 1 (net positive -> red mean) -->
      <g transform="translate(20, 38)">
        <rect x="0" y="0" width="30" height="30" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
        <rect x="2" y="2" width="12" height="12" fill="#dc2626"/>
        <rect x="16" y="2" width="12" height="12" fill="#fca5a5"/>
        <rect x="2" y="16" width="12" height="12" fill="#ef4444"/>
        <rect x="16" y="16" width="12" height="12" fill="#1d4ed8"/>
        <line x1="35" y1="15" x2="62" y2="15" stroke="#64748b" stroke-width="1.8"/>
        <polygon points="59,11 67,15 59,19" fill="#64748b"/>
        <rect x="72" y="1" width="44" height="28" rx="5" fill="#ef4444" stroke="#b91c1c" stroke-width="1.3"/>
        <text x="94" y="21" text-anchor="middle" class="anova-pct">m<tspan dy="4" font-size="14">1</tspan></text>
        <text x="124" y="21" class="small-label">pair 1</text>
      </g>

      <!-- Pair 2 (net negative -> blue mean) -->
      <g transform="translate(20, 82)">
        <rect x="0" y="0" width="30" height="30" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
        <rect x="2" y="2" width="12" height="12" fill="#3b82f6"/>
        <rect x="16" y="2" width="12" height="12" fill="#fca5a5"/>
        <rect x="2" y="16" width="12" height="12" fill="#1d4ed8"/>
        <rect x="16" y="16" width="12" height="12" fill="#60a5fa"/>
        <line x1="35" y1="15" x2="62" y2="15" stroke="#64748b" stroke-width="1.8"/>
        <polygon points="59,11 67,15 59,19" fill="#64748b"/>
        <rect x="72" y="1" width="44" height="28" rx="5" fill="#3b82f6" stroke="#1d4ed8" stroke-width="1.3"/>
        <text x="94" y="21" text-anchor="middle" class="anova-pct">m<tspan dy="4" font-size="14">2</tspan></text>
        <text x="124" y="21" class="small-label">pair 2</text>
      </g>

      <!-- Vertical ellipsis -->
      <text x="114" y="133" text-anchor="middle" font-size="22" font-weight="700" fill="#64748b">⋮</text>

      <!-- Pair N (mild positive -> light-red #fca5a5 mean with dark-red #7f1d1d text) -->
      <g transform="translate(20, 146)">
        <rect x="0" y="0" width="30" height="30" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
        <rect x="2" y="2" width="12" height="12" fill="#fca5a5"/>
        <rect x="16" y="2" width="12" height="12" fill="#f8fafc"/>
        <rect x="2" y="16" width="12" height="12" fill="#93c5fd"/>
        <rect x="16" y="16" width="12" height="12" fill="#ef4444"/>
        <line x1="35" y1="15" x2="62" y2="15" stroke="#64748b" stroke-width="1.8"/>
        <polygon points="59,11 67,15 59,19" fill="#64748b"/>
        <rect x="72" y="1" width="44" height="28" rx="5" fill="#fca5a5" stroke="#dc2626" stroke-width="1.3"/>
        <text x="94" y="21" text-anchor="middle" font-size="18.5" font-weight="700" fill="#7f1d1d">m<tspan dy="4" font-size="14">N</tspan></text>
        <text x="124" y="21" class="small-label">pair N</text>
      </g>
    </g>

    <!-- Spearman + ANOVA on right (centered at y=108..176) -->
    <g transform="translate(994, 108)">
      <rect x="0" y="0" width="292" height="68" class="rho-box"/>
      <text x="146" y="27" text-anchor="middle" class="rho-top">Pool all site pairs, then:</text>
      <text x="146" y="52" text-anchor="middle" class="rho-bot">Spearman's ρ (pred. vs label)</text>
    </g>
    {_anova_bar_unified(994, 264, 292, 3)}
    </g>
  </g>

  <!-- ================= SUBFIGURE g: LEVEL 4 (PARTNER LEVEL) ================= -->
  <g transform="translate({cx}, {ys[3]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-4"/>
    <text x="18" y="30" class="title-text" fill="#047857">Partner level</text>
    <text x="{cw-18}" y="30" text-anchor="end" class="desc-text">Average offset caused by partner identity</text>
    <line x1="534" y1="54" x2="534" y2="310" class="divider"/>

    <g transform="translate(34, 0)">
    <!-- Starting point box centered vertically with Top subplot (y=62..148, center y=105) -->
    <g transform="translate(526, 62)">
      <rect x="0" y="0" width="144" height="86" class="step-box" fill="#ecfdf5" stroke="#6ee7b7"/>
      <text x="72" y="28" text-anchor="middle" class="step-title" fill="#065f46">Floor- &amp;</text>
      <text x="72" y="50" text-anchor="middle" class="step-title" fill="#065f46">site-pair-</text>
      <text x="72" y="72" text-anchor="middle" class="step-title" fill="#065f46">corrected</text>
    </g>
    <line x1="672" y1="105" x2="700" y2="105" stroke="#475569" stroke-width="2.0"/>
    <polygon points="697,100.5 705,105 697,109.5" fill="#475569"/>

    <!-- TOP SUBPLOT (w=254, right edge 962) -->
    <g transform="translate(708, 50)">
      <rect x="0" y="0" width="254" height="112" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <text x="54" y="45" text-anchor="end" class="axis-label">site i</text>

      <!-- Col 1 (b1, cx=81) -->
      <g transform="translate(73, 5)">
        <rect x="0" y="0" width="16" height="16" fill="#dc2626" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
        <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
        <rect x="0" y="87" width="16" height="16" rx="2" fill="#ef4444" stroke="#991b1c" stroke-width="1.2"/>
      </g>
      <!-- Col 2 (b2, cx=127) -->
      <g transform="translate(119, 5)">
        <rect x="0" y="0" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="16" height="16" fill="#1d4ed8" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="16" height="16" fill="#1e40af" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
        <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
        <rect x="0" y="87" width="16" height="16" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
      </g>
      <!-- Col 3 (b3, cx=173) -->
      <g transform="translate(165, 5)">
        <rect x="0" y="0" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="16" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
        <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
        <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
        <rect x="0" y="87" width="16" height="16" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
      </g>
      <!-- Col 4 (b4, cx=219) -->
      <g transform="translate(211, 5)">
        <rect x="0" y="0" width="16" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="17" width="16" height="16" fill="#bfdbfe" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="34" width="16" height="16" fill="#3b82f6" stroke="#334155" stroke-width="0.9"/>
        <rect x="0" y="51" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.9"/>
        <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
        <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
        <rect x="0" y="87" width="16" height="16" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
      </g>
    </g>

    <!-- Arrow down between Top and Bottom subplots (x=858) -->
    <line x1="858" y1="164" x2="858" y2="175" stroke="#475569" stroke-width="2.0"/>
    <polygon points="853.5,173 862.5,173 858,181" fill="#475569"/>

    <!-- Y-axis label placed horizontally to the left of Bottom subplot -->
    <text x="698" y="214" text-anchor="end" class="axis-label">Offset over</text>
    <text x="698" y="236" text-anchor="end" class="axis-label">site i</text>
    <text x="698" y="258" text-anchor="end" class="axis-label">mutants</text>

    <!-- BOTTOM SUBPLOT (w=254, h=102, right edge 962) -->
    <g transform="translate(708, 182)">
      <rect x="0" y="0" width="254" height="102" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <line x1="44" y1="42" x2="244" y2="42" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
      <text x="38" y="48" text-anchor="end" class="small-label" font-weight="700">0</text>
      <line x1="44" y1="8" x2="44" y2="76" stroke="#475569" stroke-width="1.6"/>

      <g transform="translate(81, 0)">
        <line x1="0" y1="42" x2="0" y2="27" stroke="#dc2626" stroke-width="2.0"/>
        <polygon points="-4,29 4,29 0,22" fill="#dc2626"/>
        <rect x="-8" y="5" width="16" height="16" rx="2" fill="#ef4444" stroke="#991b1c" stroke-width="1.2"/>
        <text x="0" y="94" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">1</tspan></text>
      </g>
      <g transform="translate(127, 0)">
        <rect x="-8" y="34" width="16" height="16" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
        <text x="0" y="94" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">2</tspan></text>
      </g>
      <g transform="translate(173, 0)">
        <line x1="0" y1="42" x2="0" y2="33" stroke="#dc2626" stroke-width="2.0"/>
        <polygon points="-4,35 4,35 0,28" fill="#dc2626"/>
        <rect x="-8" y="11" width="16" height="16" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
        <text x="0" y="94" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">3</tspan></text>
      </g>
      <g transform="translate(219, 0)">
        <line x1="0" y1="42" x2="0" y2="54" stroke="#2563eb" stroke-width="2.0"/>
        <polygon points="-4,52 4,52 0,59" fill="#2563eb"/>
        <rect x="-8" y="59" width="16" height="16" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
        <text x="0" y="94" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">4</tspan></text>
      </g>
    </g>
    <text x="858" y="305" text-anchor="middle" class="axis-label">Partner identity at site j</text>

    <!-- Spearman + ANOVA on right (centered at y=108..176) -->
    <g transform="translate(994, 108)">
      <rect x="0" y="0" width="292" height="68" class="rho-box"/>
      <text x="146" y="27" text-anchor="middle" class="rho-top">Pool all partner offsets, then:</text>
      <text x="146" y="52" text-anchor="middle" class="rho-bot">Spearman's ρ (pred. vs label)</text>
    </g>
    {_anova_bar_unified(994, 264, 292, 4)}
    </g>
  </g>

  <!-- ================= SUBFIGURE h: LEVEL 5 (MUTANT INTERACTION LEVEL) ================= -->
  <g transform="translate({cx}, {ys[4]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-5"/>
    <text x="18" y="30" class="title-text" fill="#6d28d9">Mutant interaction level (finest; noisy)</text>
    <text x="{cw-18}" y="30" text-anchor="end" class="desc-text">Isolate mutant-pair-specific effects</text>
    <line x1="534" y1="54" x2="534" y2="310" class="divider"/>

    <g transform="translate(34, 0)">
    <!-- Clean single-line purple pill matching Panel f vertical geometry (x=526..962, y=56..92) -->
    <g transform="translate(526, 56)">
      <rect x="0" y="0" width="436" height="36" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
      <text x="218" y="24" text-anchor="middle" class="step-title" fill="#5b21b6">Double-centered interactions</text>
    </g>
    <line x1="636" y1="94" x2="636" y2="106" stroke="#475569" stroke-width="2.0"/>
    <polygon points="631.5,104 640.5,104 636,112" fill="#475569"/>

    <!-- SUBPLOT 1: Double-centered 4x4 TRUE SQUARE matrix (y=112..304, w=220) -->
    <g transform="translate(526, 112)">
      <rect x="0" y="0" width="220" height="192" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <text x="110" y="23" text-anchor="middle" class="box-title">Row &amp; col means = 0</text>

      <g transform="translate(16, 36)">
        <rect x="0" y="0" width="99" height="99" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>
        <g transform="translate(3, 3)">
{p5_cells_big_svg}
        </g>

        <!-- 4 rightward arrows -> white 4x1 column vector (= 0) -->
        <g transform="translate(103, 3)">
          <line x1="0" y1="10.5" x2="13" y2="10.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,7.5 17,10.5 11,13.5" fill="#64748b"/>
          <line x1="0" y1="34.5" x2="13" y2="34.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,31.5 17,34.5 11,37.5" fill="#64748b"/>
          <line x1="0" y1="58.5" x2="13" y2="58.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,55.5 17,58.5 11,61.5" fill="#64748b"/>
          <line x1="0" y1="82.5" x2="13" y2="82.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,79.5 17,82.5 11,85.5" fill="#64748b"/>

          <rect x="20" y="0" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="24" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="48" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="72" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <text x="48" y="53" class="axis-label">= 0</text>
        </g>

        <!-- 4 downward arrows -> white 1x4 row vector (= 0) -->
        <g transform="translate(3, 103)">
          <line x1="10.5" y1="0" x2="10.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="7.5,10 13.5,10 10.5,16" fill="#64748b"/>
          <line x1="34.5" y1="0" x2="34.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="31.5,10 37.5,10 34.5,16" fill="#64748b"/>
          <line x1="58.5" y1="0" x2="58.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="55.5,10 61.5,10 58.5,16" fill="#64748b"/>
          <line x1="82.5" y1="0" x2="82.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="79.5,10 85.5,10 82.5,16" fill="#64748b"/>

          <rect x="0" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="24" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="48" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="72" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <text x="102" y="36" class="axis-label">= 0</text>
        </g>
      </g>
    </g>

    <!-- Arrow right to Subplot 2 (vertical center y=208) -->
    <line x1="748" y1="208" x2="762" y2="208" stroke="#475569" stroke-width="2.0"/>
    <polygon points="759,203.5 767,208 759,212.5" fill="#475569"/>

    <!-- SUBPLOT 2: Pool all cells (y=112..304, w=192, right edge 962) -->
    <g transform="translate(770, 112)">
      <rect x="0" y="0" width="192" height="192" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4" rx="6"/>
      <text x="96" y="23" text-anchor="middle" class="step-title" fill="#5b21b6">Pool all cells</text>

      <g transform="translate(10, 72)">
        <rect x="10" y="-10" width="76" height="76" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
        <rect x="5" y="-5" width="76" height="76" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1"/>
        <rect x="0" y="0" width="76" height="76" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
        <g transform="translate(3, 3)">
{p5_cells_small_svg}
        </g>
      </g>

      <line x1="93" y1="110" x2="108" y2="110" stroke="#5b21b6" stroke-width="2.0"/>
      <polygon points="105,105.5 113,110 105,114.5" fill="#5b21b6"/>

      <g transform="translate(114, 40)">
        <rect x="4" y="4" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.95" transform="rotate(-14 12 12)"/>
        <rect x="28" y="2" width="16" height="16" fill="#3b82f6" stroke="#334155" stroke-width="0.95" transform="rotate(18 36 10)"/>
        <rect x="52" y="10" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.95" transform="rotate(-8 60 18)"/>
        <rect x="0" y="36" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.95" transform="rotate(22 8 44)"/>
        <rect x="20" y="30" width="16" height="16" fill="#ffffff" stroke="#334155" stroke-width="0.95" transform="rotate(-12 28 38)"/>
        <rect x="40" y="36" width="16" height="16" fill="#dc2626" stroke="#334155" stroke-width="0.95" transform="rotate(15 48 44)"/>
        <rect x="56" y="34" width="16" height="16" fill="#2563eb" stroke="#334155" stroke-width="0.95" transform="rotate(-19 64 42)"/>
        <rect x="6" y="70" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.95" transform="rotate(-9 14 78)"/>
        <rect x="28" y="64" width="16" height="16" fill="#60a5fa" stroke="#334155" stroke-width="0.95" transform="rotate(25 36 72)"/>
        <rect x="52" y="70" width="16" height="16" fill="#bfdbfe" stroke="#334155" stroke-width="0.95" transform="rotate(-16 60 78)"/>
        <rect x="2" y="106" width="16" height="16" fill="#1d4ed8" stroke="#334155" stroke-width="0.95" transform="rotate(11 10 114)"/>
        <rect x="22" y="102" width="16" height="16" fill="#fecaca" stroke="#334155" stroke-width="0.95" transform="rotate(-21 30 110)"/>
        <rect x="42" y="110" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.95" transform="rotate(9 50 118)"/>
        <rect x="56" y="100" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.95" transform="rotate(-12 64 108)"/>
      </g>
    </g>

    <!-- Pred note + Spearman + Est. noise + ANOVA on right (x=994, w=292, balanced spacing) -->
    <rect x="994" y="60" width="292" height="38" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
    <text x="1140" y="85" text-anchor="middle" font-size="16.8" font-weight="700" fill="#5b21b6">Pred.: unsmoothed δΔΔG'</text>
    <g transform="translate(994, 114)">
      <rect x="0" y="0" width="292" height="68" class="rho-box"/>
      <text x="146" y="27" text-anchor="middle" class="rho-top">Pool all interactions, then:</text>
      <text x="146" y="52" text-anchor="middle" class="rho-bot">Spearman's ρ (pred. vs label)</text>
    </g>
    <g transform="translate(994, 202)">
      <rect x="0" y="2" width="14" height="14" rx="2" fill="#0f172a" stroke="#5b21b6" stroke-width="1.1"/>
      <text x="20" y="15" font-size="16.8" font-weight="600" fill="#334155">Est. assay noise: 3.4–5.1%</text>
    </g>
    {_anova_bar_unified(994, 264, 292, 5)}
    </g>
  </g>

  <!-- ================= UNLABELLED INTER-SUBFIGURE ARROWS (ON TOP OF CARDS) ================= -->
  <g transform="translate(34, 0)">
  <!-- e (Flattened residuals bottom: x=857, y=578) -> f (Floor-corrected data top: x=616, y=754) -->
  <path d="M 857 578 L 857 685 L 616 685 L 616 746" fill="none" stroke="#2563eb" stroke-width="2.6" stroke-linejoin="round"/>
  <polygon points="611,744 621,744 616,754" fill="#2563eb"/>

  <!-- f (Stacked site-pair matrices bottom: x=616, y=1002 AND Mean per site pair bottom: x=851, y=1002) -> merging into g (Floor- & site-pair-corrected top: x=598, y=1106) -->
  <path d="M 851 1002 L 851 1031 L 598 1031 L 598 1098" fill="none" stroke="#ea580c" stroke-width="2.6" stroke-linejoin="round"/>
  <path d="M 616 1002 L 616 1031" fill="none" stroke="#ea580c" stroke-width="2.6"/>
  <circle cx="616" cy="1031" r="4.0" fill="#ea580c"/>
  <polygon points="593,1096 603,1096 598,1106" fill="#ea580c"/>

  <!-- g (Floor- & site-pair-corrected bottom: x=562, y=1192 AND Partner offset plot left bottom: x=724, y=1328) -> merging into h (Double-centered interactions top: x=562, y=1446) -->
  <path d="M 562 1192 L 562 1438" fill="none" stroke="#059669" stroke-width="2.6"/>
  <path d="M 724 1328 L 724 1375 L 562 1375" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="562" cy="1375" r="4.0" fill="#059669"/>
  <polygon points="557,1436 567,1436 562,1446" fill="#059669"/>
  </g>
</svg>
'''
    return svg


def _anova_bar_unified_4row(x: float, y: float, w: float, active_level: int) -> str:
    """Render 4-level domain-grouped ANOVA bar on Homology-Restricted MegaScale test doubles (n=12,455, 13 domains).

    Exact nested 2-way OLS partition under per-domain floor smoothing (adaptive <=15-bin smoother per domain):
      - Per-domain floor trend E_d[δΔΔG | ΔG_add]:  67.78% -> 67.8% (blue)
      - Remaining non-floor variance (32.22% -> 32.2%):
          * Within-domain site-pair mean:            9.41% ->  9.4% (orange)
          * Partner main effects (2-way OLS):       15.49% -> 15.5% (green)
          * Mutant-pair interaction (cell residual): 7.32% ->  7.3% (purple-to-black noise gradient)
    """
    w1 = w * 0.6778
    w2 = w * 0.0941
    w3 = w * 0.1549
    w4 = w - w1 - w2 - w3
    h = 32.0
    op1 = "1.0" if active_level == 1 else "0.35"
    op2 = "1.0" if active_level in (1, 2) else "0.35"
    op3 = "1.0" if active_level in (1, 2, 3) else "0.35"
    op4 = "1.0" if active_level in (1, 2, 4) else "0.35"
    st1 = "#1d4ed8" if op1 == "1.0" else "#cbd5e1"
    st2 = "#c2410c" if op2 == "1.0" else "#cbd5e1"
    st3 = "#047857" if op3 == "1.0" else "#cbd5e1"
    st4 = "#5b21b6" if op4 == "1.0" else "#cbd5e1"

    parts = [
        f'<g transform="translate({x:.1f}, {y:.1f})">',
        '  <text x="0" y="-12" class="anova-label">Variance explained:</text>',
        f'  <rect x="0" y="0" width="{w1:.1f}" height="{h:.1f}" fill="#2563eb" opacity="{op1}" stroke="{st1}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1:.1f}" y="0" width="{w2:.1f}" height="{h:.1f}" fill="#ea580c" opacity="{op2}" stroke="{st2}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2:.1f}" y="0" width="{w3:.1f}" height="{h:.1f}" fill="#059669" opacity="{op3}" stroke="{st3}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2+w3:.1f}" y="0" width="{w4:.1f}" height="{h:.1f}" fill="url(#cellNoiseGrad)" opacity="{op4}" stroke="{st4}" stroke-width="1.2" rx="3"/>',
    ]
    if active_level == 1:
        parts.append(f'  <text x="{w1/2:.1f}" y="22.5" text-anchor="middle" class="anova-pct">67.8%</text>')
    elif active_level == 2:
        parts.append(f'  <text x="{w:.1f}" y="-12" text-anchor="end" class="anova-pct-above-2">32.2%</text>')
    elif active_level == 3:
        parts.append(f'  <text x="{w1 + w2 + w3/2:.1f}" y="-12" text-anchor="middle" class="anova-pct-above-4">15.5%</text>')
    elif active_level == 4:
        parts.append(f'  <text x="{w:.1f}" y="-12" text-anchor="end" class="anova-pct-above">7.3%</text>')
    parts.append('</g>')
    return "\n".join(parts)


def make_epistasis_levels_unified_4row() -> str:
    """Generate unified 4-row domain-grouped cards (1348 x 1590) for Main Figure 2 d–g.

    Levels (all evaluated strictly per domain, then averaged across the 13 test domains):
      d. Raw non-additivity (67.8% per-domain floor trend, 32.2% non-floor)
      e. Floor-corrected epistasis (per-domain E_d[δΔΔG | x] subtracted; 32.2% remaining)
      f. Partner level (site-pair-centered −9.4% pair; 15.5% partner main effects)
      g. Mutant interaction level (double-centered unsmoothed δΔΔG' vs floor-corrected r; 7.3%, noise 3.4–5.1%)
    """
    W, H = 1348, 1590
    cx, cw, ch, hh = 4, 1340, 356, 46
    ys = [6, 396, 786, 1176]

    # Panel d scatter: 3 domain clouds with distinct offsets + per-domain dashed trend lines
    s1 = 232.0 / 192.0
    dom1_pts = [(26, 126), (44, 140), (62, 102), (80, 118), (96, 80), (114, 92), (132, 54), (152, 66), (168, 34)]
    dom2_pts = [(24, 174), (46, 156), (64, 166), (84, 136), (104, 148), (122, 114), (142, 124), (160, 94), (174, 102)]
    domM_pts = [(28, 146), (50, 124), (70, 136), (90, 104), (110, 112), (128, 76), (146, 86), (164, 52), (176, 62)]
    p1_dots = [
        f'      <line x1="{22*s1:.1f}" y1="{138*s1:.1f}" x2="{172*s1:.1f}" y2="{34*s1:.1f}" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
        f'      <line x1="{20*s1:.1f}" y1="{176*s1:.1f}" x2="{178*s1:.1f}" y2="{94*s1:.1f}" stroke="#d97706" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
        f'      <line x1="{24*s1:.1f}" y1="{152*s1:.1f}" x2="{178*s1:.1f}" y2="{54*s1:.1f}" stroke="#059669" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
    ]
    for px, py in dom1_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.6" fill="#2563eb" opacity="0.88"/>')
    for px, py in dom2_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.6" fill="#f59e0b" opacity="0.88"/>')
    for px, py in domM_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.6" fill="#10b981" opacity="0.88"/>')
    p1_dots_svg = "\n".join(p1_dots)

    # Panel e: 3 domain-specific floor curves + curve-anchored residual sticks
    s2 = 172.0 / 184.0
    raw_poly_mid = [
        (16, 40.0), (28, 52.5), (42, 66.5), (56, 80.0), (72, 94.5),
        (90, 109.5), (108, 122.5), (128, 134.8), (148, 144.4), (168, 151.4),
    ]
    poly_mid = " ".join(f"{px*s2:.2f},{py*s2:.2f}" for px, py in raw_poly_mid)
    poly_hi = " ".join(f"{px*s2:.2f},{max(10.0, (py-22.0)*s2):.2f}" for px, py in raw_poly_mid)
    poly_lo = " ".join(f"{px*s2:.2f},{min(166.0, (py+18.0)*s2):.2f}" for px, py in raw_poly_mid)

    # Colored sticks anchored to the 3 domain curves (showing per-domain subtraction)
    dom_sticks = [
        (28, 52.5 - 22.0, -14.0, "#2563eb"),
        (64, 87.2 - 22.0, +16.0, "#2563eb"),
        (114, 126.4 - 22.0, -14.0, "#2563eb"),
        (154, 146.8 - 22.0, +12.0, "#2563eb"),
        (42, 66.5, +15.0, "#10b981"),
        (90, 109.5, -16.0, "#10b981"),
        (138, 139.6, +14.0, "#10b981"),
        (52, 76.0 + 18.0, -15.0, "#f59e0b"),
        (102, 118.0 + 18.0, +14.0, "#f59e0b"),
        (146, 143.5 + 18.0, -13.0, "#f59e0b"),
    ]
    g_sticks, f_sticks = [], []
    sx_f = 166.0 / 184.0
    y0_f = 74.0
    for x0, yc, dy, col in dom_sticks:
        gx, gy1, gy2 = x0 * s2, yc * s2, (yc + dy) * s2
        g_sticks.append(f'      <line x1="{gx:.2f}" y1="{gy1:.2f}" x2="{gx:.2f}" y2="{gy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        g_sticks.append(f'      <circle cx="{gx:.2f}" cy="{gy2:.2f}" r="3.6" fill="{col}"/>')
        fx, fy2 = 12.0 + x0 * sx_f, y0_f + dy * 1.15
        f_sticks.append(f'        <line x1="{fx:.2f}" y1="{y0_f:.2f}" x2="{fx:.2f}" y2="{fy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        f_sticks.append(f'        <circle cx="{fx:.2f}" cy="{fy2:.2f}" r="3.6" fill="{col}"/>')
    g_sticks_svg = "\n".join(g_sticks)
    f_sticks_svg = "\n".join(f_sticks)

    # Panel g: double-centered 4x4 matrices
    p5_mat = [
        ["#ef4444", "#fca5a5", "#93c5fd", "#3b82f6"],
        ["#fca5a5", "#3b82f6", "#ef4444", "#93c5fd"],
        ["#93c5fd", "#3b82f6", "#fca5a5", "#ef4444"],
        ["#3b82f6", "#ef4444", "#3b82f6", "#fca5a5"],
    ]
    p5_cells_big, p5_cells_small = [], []
    for r in range(4):
        for c in range(4):
            col = p5_mat[r][c]
            p5_cells_big.append(f'          <rect x="{c*24}" y="{r*24}" width="21" height="21" fill="{col}"/>')
            p5_cells_small.append(f'          <rect x="{c*18}" y="{r*18}" width="16" height="16" fill="{col}"/>')
    p5_cells_big_svg = "\n".join(p5_cells_big)
    p5_cells_small_svg = "\n".join(p5_cells_small)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="'Liberation Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif">
  <defs>
    <style>
      .bg {{ fill: #ffffff; }}
      .panel-card {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.8; rx: 12; }}
      .hdr-1 {{ fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.6; }}
      .hdr-2 {{ fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.6; }}
      .hdr-4 {{ fill: #ecfdf5; stroke: #6ee7b7; stroke-width: 1.6; }}
      .hdr-5 {{ fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.6; }}
      .title-text {{ font-size: 22.5px; font-weight: 700; fill: #0f172a; }}
      .desc-text {{ font-size: 20.0px; font-weight: 500; fill: #475569; }}
      .step-box {{ rx: 7; stroke-width: 1.5; }}
      .step-title {{ font-size: 19.5px; font-weight: 700; }}
      .box-title {{ font-size: 18.2px; font-weight: 700; fill: #1e293b; }}
      .axis-label {{ font-size: 19.5px; font-weight: 600; fill: #334155; }}
      .small-label {{ font-size: 19.2px; font-weight: 500; fill: #334155; }}
      .formula-text {{ font-size: 19.2px; font-weight: 600; fill: #0f172a; }}
      .rho-box {{ fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.5; rx: 8; }}
      .rho-top {{ font-size: 17.8px; font-weight: 600; fill: #475569; }}
      .rho-bot {{ font-size: 17.4px; font-weight: 700; fill: #0f172a; }}
      .anova-label {{ font-size: 19.8px; font-weight: 600; fill: #334155; }}
      .anova-pct {{ font-size: 19.5px; font-weight: 700; fill: #ffffff; }}
      .anova-pct-above {{ font-size: 19.8px; font-weight: 700; fill: #5b21b6; }}
      .anova-pct-above-2 {{ font-size: 19.8px; font-weight: 700; fill: #1e3a8a; }}
      .anova-pct-above-4 {{ font-size: 19.8px; font-weight: 700; fill: #047857; }}
      .divider {{ stroke: #cbd5e1; stroke-width: 1.5; stroke-dasharray: 5,4; }}
    </style>
    <linearGradient id="cellNoiseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="31%" stop-color="#7c3aed"/>
      <stop offset="54%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" class="bg"/>

  <!-- ================= SUBFIGURE d: LEVEL 1 (RAW NON-ADDITIVITY) ================= -->
  <g transform="translate({cx}, {ys[0]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-1"/>
    <text x="18" y="31" class="title-text">Raw non-additivity</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Per-domain correlation on raw epistasis</text>
    <path d="M 668,56 L 668,148 L 548,148 L 548,344" fill="none" class="divider"/>

    <!-- Domain legend -->
    <g transform="translate(566, 188)">
      <rect x="0" y="0" width="118" height="76" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" rx="5"/>
      <circle cx="14" cy="18" r="4.0" fill="#2563eb"/><text x="26" y="23" font-size="16.2" font-weight="500" fill="#334155">Domain 1</text>
      <circle cx="14" cy="39" r="4.0" fill="#f59e0b"/><text x="26" y="44" font-size="16.2" font-weight="500" fill="#334155">Domain 2</text>
      <circle cx="14" cy="60" r="4.0" fill="#10b981"/><text x="26" y="65" font-size="16.2" font-weight="500" fill="#334155">Domain M</text>
    </g>

    <!-- Square scatter plot (232 x 232) with per-domain trend lines -->
    <g transform="translate(740, 66)">
      <rect x="0" y="0" width="232" height="232" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" rx="5"/>
      <line x1="0" y1="232" x2="232" y2="232" stroke="#475569" stroke-width="1.8"/>
      <line x1="0" y1="0" x2="0" y2="232" stroke="#475569" stroke-width="1.8"/>
{p1_dots_svg}
      <text x="116" y="262" text-anchor="middle" class="axis-label">Predicted δΔΔG</text>
      <text x="-116" y="-16" transform="rotate(-90)" text-anchor="middle" class="axis-label">Observed δΔΔG</text>
    </g>

    <g transform="translate(34, 0)">
      <text x="1140" y="88" text-anchor="middle" class="axis-label">Raw departure from additivity</text>
      <text x="1140" y="116" text-anchor="middle" class="formula-text">δΔΔG = ΔΔG<tspan dy="4" font-size="14">AB</tspan><tspan dy="-4" dx="5">− (ΔΔG</tspan><tspan dy="4" font-size="14">A</tspan><tspan dy="-4" dx="5">+ ΔΔG</tspan><tspan dy="4" font-size="14">B</tspan><tspan dy="-4">)</tspan></text>

      <g transform="translate(994, 150)">
        <rect x="0" y="0" width="292" height="72" class="rho-box"/>
        <text x="146" y="29" text-anchor="middle" class="rho-top">Within each domain, then avg:</text>
        <text x="146" y="55" text-anchor="middle" class="rho-bot">Mean Spearman's ρ (pred. vs label)</text>
      </g>
      {_anova_bar_unified_4row(994, 294, 292, 1)}
    </g>
  </g>

  <!-- ================= SUBFIGURE e: LEVEL 2 (FLOOR-CORRECTED EPISTASIS) ================= -->
  <g transform="translate({cx}, {ys[1]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-2"/>
    <text x="18" y="31" class="title-text" fill="#1d4ed8">Floor-corrected epistasis</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Per-domain assay floor subtraction</text>
    <line x1="534" y1="56" x2="534" y2="344" class="divider"/>

    <g transform="translate(34, 0)">
      <!-- Square Per-domain curve box (172 x 172) -->
      <g transform="translate(538, 86)">
        <text x="86" y="-12" text-anchor="middle" class="box-title">Per-domain E<tspan dy="3" font-size="14">d</tspan><tspan dy="-3">[δΔΔG | x]</tspan></text>
        <rect x="0" y="0" width="172" height="172" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="5"/>
        <line x1="0" y1="172" x2="172" y2="172" stroke="#475569" stroke-width="1.7"/>
        <line x1="0" y1="0" x2="0" y2="172" stroke="#475569" stroke-width="1.7"/>
{g_sticks_svg}
        <polyline points="{poly_hi}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        <polyline points="{poly_mid}" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        <polyline points="{poly_lo}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        <text x="86" y="196" text-anchor="middle" font-size="16.2" font-weight="600" fill="#334155">ΔG<tspan dy="3" font-size="12.5">add</tspan><tspan dy="-3" dx="4">(meas.)</tspan></text>
        <text x="86" y="218" text-anchor="middle" font-size="16.2" font-weight="600" fill="#334155">ΣΔΔG' (pred.)</text>
        <text x="-86" y="-14" transform="rotate(-90)" text-anchor="middle" class="axis-label">δΔΔG</text>
      </g>

      <!-- Rightward blue arrow to Flattened residuals -->
      <line x1="718" y1="172" x2="754" y2="172" stroke="#1d4ed8" stroke-width="2.5"/>
      <polygon points="751,167 761,172 751,177" fill="#1d4ed8"/>

      <!-- Flattened residuals (r, r') box (186 x 148) -->
      <g transform="translate(768, 98)">
        <text x="93" y="-12" text-anchor="middle" class="box-title" fill="#1e3a8a">Flattened residuals (r, r')</text>
        <rect x="0" y="0" width="186" height="148" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" rx="5"/>
        <line x1="0" y1="148" x2="186" y2="148" stroke="#475569" stroke-width="1.5"/>
        <line x1="0" y1="0" x2="0" y2="148" stroke="#475569" stroke-width="1.5"/>
        <line x1="16" y1="74" x2="178" y2="74" stroke="#1e293b" stroke-width="2.1" stroke-dasharray="5,3"/>
        <text x="13" y="80" text-anchor="end" class="small-label" font-weight="700">0</text>
{f_sticks_svg}
      </g>

      <!-- Formula + Spearman + ANOVA on right -->
      <rect x="994" y="70" width="292" height="64" class="step-box" fill="#eff6ff" stroke="#93c5fd"/>
      <text x="1140" y="95" text-anchor="middle" font-size="14.2" font-weight="700" fill="#1e3a8a">Meas.: r = δΔΔG − E<tspan dy="3" font-size="11.0">d</tspan><tspan dy="-3">[δΔΔG | ΔG</tspan><tspan dy="3" font-size="11.0">add</tspan><tspan dy="-3">]</tspan></text>
      <text x="1140" y="120" text-anchor="middle" font-size="14.2" font-weight="700" fill="#1e3a8a">Pred.: r' = δΔΔG' − E<tspan dy="3" font-size="11.0">d</tspan><tspan dy="-3">[δΔΔG' | ΣΔΔG']</tspan></text>

      <g transform="translate(994, 156)">
        <rect x="0" y="0" width="292" height="72" class="rho-box"/>
        <text x="146" y="29" text-anchor="middle" class="rho-top">Within each domain, then avg:</text>
        <text x="146" y="55" text-anchor="middle" class="rho-bot">Mean Spearman's ρ (pred. vs label)</text>
      </g>
      {_anova_bar_unified_4row(994, 294, 292, 2)}
    </g>
  </g>

  <!-- ================= SUBFIGURE f: LEVEL 3 (PARTNER LEVEL) ================= -->
  <g transform="translate({cx}, {ys[2]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-4"/>
    <text x="18" y="31" class="title-text" fill="#047857">Partner level</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Average offset caused by partner identity</text>
    <line x1="534" y1="56" x2="534" y2="344" class="divider"/>

    <g transform="translate(34, 0)">
      <!-- Starting point box centered vertically with Top subplot -->
      <g transform="translate(524, 68)">
        <rect x="0" y="0" width="152" height="100" class="step-box" fill="#ecfdf5" stroke="#6ee7b7"/>
        <text x="76" y="29" text-anchor="middle" class="step-title" fill="#065f46">Site-pair-</text>
        <text x="76" y="53" text-anchor="middle" class="step-title" fill="#065f46">centered</text>
        <text x="76" y="80" text-anchor="middle" font-size="16.8" font-weight="600" fill="#c2410c">(−9.4% pair)</text>
      </g>
      <line x1="678" y1="118" x2="700" y2="118" stroke="#475569" stroke-width="2.0"/>
      <polygon points="697,113.5 705,118 697,122.5" fill="#475569"/>

      <!-- TOP SUBPLOT -->
      <g transform="translate(708, 60)">
        <rect x="0" y="0" width="254" height="116" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
        <text x="54" y="47" text-anchor="end" class="axis-label">site i</text>
        <g transform="translate(73, 7)">
          <rect x="0" y="0" width="16" height="16" fill="#dc2626" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="17" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="34" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="51" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
          <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
          <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
          <rect x="0" y="87" width="16" height="16" rx="2" fill="#ef4444" stroke="#991b1c" stroke-width="1.2"/>
        </g>
        <g transform="translate(119, 7)">
          <rect x="0" y="0" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="17" width="16" height="16" fill="#1d4ed8" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="34" width="16" height="16" fill="#1e40af" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="51" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
          <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
          <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
          <rect x="0" y="87" width="16" height="16" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
        </g>
        <g transform="translate(165, 7)">
          <rect x="0" y="0" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="17" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="34" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="51" width="16" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
          <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
          <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
          <rect x="0" y="87" width="16" height="16" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
        </g>
        <g transform="translate(211, 7)">
          <rect x="0" y="0" width="16" height="16" fill="#f8fafc" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="17" width="16" height="16" fill="#bfdbfe" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="34" width="16" height="16" fill="#3b82f6" stroke="#334155" stroke-width="0.9"/>
          <rect x="0" y="51" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.9"/>
          <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>
          <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>
          <rect x="0" y="87" width="16" height="16" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
        </g>
      </g>

      <line x1="858" y1="178" x2="858" y2="195" stroke="#475569" stroke-width="2.0"/>
      <polygon points="853.5,193 862.5,193 858,201" fill="#475569"/>

      <text x="698" y="236" text-anchor="end" class="axis-label">Offset over</text>
      <text x="698" y="260" text-anchor="end" class="axis-label">site i</text>
      <text x="698" y="284" text-anchor="end" class="axis-label">mutants</text>

      <!-- BOTTOM SUBPLOT -->
      <g transform="translate(708, 204)">
        <rect x="0" y="0" width="254" height="106" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
        <line x1="44" y1="44" x2="244" y2="44" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
        <text x="38" y="50" text-anchor="end" class="small-label" font-weight="700">0</text>
        <line x1="44" y1="8" x2="44" y2="78" stroke="#475569" stroke-width="1.6"/>
        <g transform="translate(81, 0)">
          <line x1="0" y1="44" x2="0" y2="28" stroke="#dc2626" stroke-width="2.0"/>
          <polygon points="-4,30 4,30 0,23" fill="#dc2626"/>
          <rect x="-8" y="6" width="16" height="16" rx="2" fill="#ef4444" stroke="#991b1c" stroke-width="1.2"/>
          <text x="0" y="98" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">1</tspan></text>
        </g>
        <g transform="translate(127, 0)">
          <rect x="-8" y="36" width="16" height="16" rx="2" fill="#e0f2fe" stroke="#60a5fa" stroke-width="1.2"/>
          <text x="0" y="98" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">2</tspan></text>
        </g>
        <g transform="translate(173, 0)">
          <line x1="0" y1="44" x2="0" y2="34" stroke="#dc2626" stroke-width="2.0"/>
          <polygon points="-4,36 4,36 0,29" fill="#dc2626"/>
          <rect x="-8" y="12" width="16" height="16" rx="2" fill="#fca5a5" stroke="#b91c1c" stroke-width="1.2"/>
          <text x="0" y="98" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">3</tspan></text>
        </g>
        <g transform="translate(219, 0)">
          <line x1="0" y1="44" x2="0" y2="56" stroke="#2563eb" stroke-width="2.0"/>
          <polygon points="-4,54 4,54 0,61" fill="#2563eb"/>
          <rect x="-8" y="61" width="16" height="16" rx="2" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.2"/>
          <text x="0" y="98" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14">4</tspan></text>
        </g>
      </g>
      <text x="858" y="336" text-anchor="middle" class="axis-label">Partner identity at site j</text>

      <!-- Spearman + ANOVA on right -->
      <g transform="translate(994, 128)">
        <rect x="0" y="0" width="292" height="72" class="rho-box"/>
        <text x="146" y="29" text-anchor="middle" class="rho-top">Within each domain, then avg:</text>
        <text x="146" y="55" text-anchor="middle" class="rho-bot">Mean Spearman's ρ (pred. vs label)</text>
      </g>
      {_anova_bar_unified_4row(994, 294, 292, 3)}
    </g>
  </g>

  <!-- ================= SUBFIGURE g: LEVEL 4 (MUTANT INTERACTION LEVEL) ================= -->
  <g transform="translate({cx}, {ys[3]})">
    <rect x="0" y="0" width="{cw}" height="{ch}" class="panel-card"/>
    <path d="M 0,{hh} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh} Z" class="hdr-5"/>
    <text x="18" y="31" class="title-text" fill="#6d28d9">Mutant interaction level (finest; noisy)</text>
    <text x="{cw-18}" y="31" text-anchor="end" class="desc-text">Isolate mutant-pair-specific effects</text>
    <line x1="534" y1="56" x2="534" y2="344" class="divider"/>

    <g transform="translate(34, 0)">
      <g transform="translate(526, 62)">
        <rect x="0" y="0" width="436" height="38" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
        <text x="218" y="26" text-anchor="middle" class="step-title" fill="#5b21b6">Double-centered interactions</text>
      </g>
      <line x1="636" y1="102" x2="636" y2="118" stroke="#475569" stroke-width="2.0"/>
      <polygon points="631.5,116 640.5,116 636,124" fill="#475569"/>

      <!-- SUBPLOT 1: Double-centered 4x4 TRUE SQUARE matrix -->
      <g transform="translate(526, 126)">
        <rect x="0" y="0" width="220" height="202" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
        <text x="110" y="25" text-anchor="middle" class="box-title">Row &amp; col means = 0</text>
        <g transform="translate(16, 40)">
          <rect x="0" y="0" width="99" height="99" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>
          <g transform="translate(3, 3)">
{p5_cells_big_svg}
          </g>
          <g transform="translate(103, 3)">
            <line x1="0" y1="10.5" x2="13" y2="10.5" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="11,7.5 17,10.5 11,13.5" fill="#64748b"/>
            <line x1="0" y1="34.5" x2="13" y2="34.5" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="11,31.5 17,34.5 11,37.5" fill="#64748b"/>
            <line x1="0" y1="58.5" x2="13" y2="58.5" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="11,55.5 17,58.5 11,61.5" fill="#64748b"/>
            <line x1="0" y1="82.5" x2="13" y2="82.5" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="11,79.5 17,82.5 11,85.5" fill="#64748b"/>
            <rect x="20" y="0" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="20" y="24" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="20" y="48" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="20" y="72" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <text x="48" y="53" class="axis-label">= 0</text>
          </g>
          <g transform="translate(3, 103)">
            <line x1="10.5" y1="0" x2="10.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="7.5,10 13.5,10 10.5,16" fill="#64748b"/>
            <line x1="34.5" y1="0" x2="34.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="31.5,10 37.5,10 34.5,16" fill="#64748b"/>
            <line x1="58.5" y1="0" x2="58.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="55.5,10 61.5,10 58.5,16" fill="#64748b"/>
            <line x1="82.5" y1="0" x2="82.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
            <polygon points="79.5,10 85.5,10 82.5,16" fill="#64748b"/>
            <rect x="0" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="24" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="48" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <rect x="72" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
            <text x="102" y="36" class="axis-label">= 0</text>
          </g>
        </g>
      </g>

      <line x1="748" y1="227" x2="762" y2="227" stroke="#475569" stroke-width="2.0"/>
      <polygon points="759,222.5 767,227 759,231.5" fill="#475569"/>

      <!-- SUBPLOT 2: Cells per domain -->
      <g transform="translate(770, 126)">
        <rect x="0" y="0" width="192" height="202" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4" rx="6"/>
        <text x="96" y="25" text-anchor="middle" class="step-title" fill="#5b21b6">Cells per domain</text>
        <g transform="translate(10, 76)">
          <rect x="10" y="-10" width="76" height="76" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
          <rect x="5" y="-5" width="76" height="76" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1"/>
          <rect x="0" y="0" width="76" height="76" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
          <g transform="translate(3, 3)">
{p5_cells_small_svg}
          </g>
        </g>
        <line x1="93" y1="114" x2="108" y2="114" stroke="#5b21b6" stroke-width="2.0"/>
        <polygon points="105,109.5 113,114 105,118.5" fill="#5b21b6"/>
        <g transform="translate(114, 46)">
          <rect x="4" y="4" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.95" transform="rotate(-14 12 12)"/>
          <rect x="28" y="2" width="16" height="16" fill="#3b82f6" stroke="#334155" stroke-width="0.95" transform="rotate(18 36 10)"/>
          <rect x="52" y="10" width="16" height="16" fill="#fca5a5" stroke="#334155" stroke-width="0.95" transform="rotate(-8 60 18)"/>
          <rect x="0" y="36" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.95" transform="rotate(22 8 44)"/>
          <rect x="20" y="30" width="16" height="16" fill="#ffffff" stroke="#334155" stroke-width="0.95" transform="rotate(-12 28 38)"/>
          <rect x="40" y="36" width="16" height="16" fill="#dc2626" stroke="#334155" stroke-width="0.95" transform="rotate(15 48 44)"/>
          <rect x="56" y="34" width="16" height="16" fill="#2563eb" stroke="#334155" stroke-width="0.95" transform="rotate(-19 64 42)"/>
          <rect x="6" y="70" width="16" height="16" fill="#f87171" stroke="#334155" stroke-width="0.95" transform="rotate(-9 14 78)"/>
          <rect x="28" y="64" width="16" height="16" fill="#60a5fa" stroke="#334155" stroke-width="0.95" transform="rotate(25 36 72)"/>
          <rect x="52" y="70" width="16" height="16" fill="#bfdbfe" stroke="#334155" stroke-width="0.95" transform="rotate(-16 60 78)"/>
          <rect x="2" y="106" width="16" height="16" fill="#1d4ed8" stroke="#334155" stroke-width="0.95" transform="rotate(11 10 114)"/>
          <rect x="22" y="102" width="16" height="16" fill="#fecaca" stroke="#334155" stroke-width="0.95" transform="rotate(-21 30 110)"/>
          <rect x="42" y="110" width="16" height="16" fill="#ef4444" stroke="#334155" stroke-width="0.95" transform="rotate(9 50 118)"/>
          <rect x="56" y="100" width="16" height="16" fill="#93c5fd" stroke="#334155" stroke-width="0.95" transform="rotate(-12 64 108)"/>
        </g>
      </g>

      <!-- Pred note + Spearman + Est. noise + ANOVA on right -->
      <rect x="994" y="64" width="292" height="40" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
      <text x="1140" y="90" text-anchor="middle" font-size="16.8" font-weight="700" fill="#5b21b6">Pred.: unsmoothed δΔΔG'</text>
      <g transform="translate(994, 122)">
        <rect x="0" y="0" width="292" height="72" class="rho-box"/>
        <text x="146" y="29" text-anchor="middle" class="rho-top">Within each domain, then avg:</text>
        <text x="146" y="55" text-anchor="middle" class="rho-bot">Mean Spearman's ρ (pred. vs label)</text>
      </g>
      <g transform="translate(994, 218)">
        <rect x="0" y="2" width="14" height="14" rx="2" fill="#0f172a" stroke="#5b21b6" stroke-width="1.1"/>
        <text x="20" y="15" font-size="17.0" font-weight="600" fill="#334155">Est. assay noise: 3.4–5.1%</text>
      </g>
      {_anova_bar_unified_4row(994, 294, 292, 4)}
    </g>
  </g>

  <!-- ================= INTER-SUBFIGURE ARROWS ================= -->
  <g transform="translate(34, 0)">
    <!-- e (Flattened residuals bottom: x=859, y=396+246=642) -> f (Site-pair-centered top: x=600, y=786+68=854) -->
    <path d="M 859 642 L 859 769 L 600 769 L 600 846" fill="none" stroke="#2563eb" stroke-width="2.6" stroke-linejoin="round"/>
    <polygon points="595,844 605,844 600,854" fill="#2563eb"/>

    <!-- f (Site-pair-centered bottom: x=562, y=786+168=954 AND Partner offset bottom: x=724, y=786+310=1096) -> g (Double-centered top: x=562, y=1176+62=1238) -->
    <path d="M 562 954 L 562 1230" fill="none" stroke="#059669" stroke-width="2.6"/>
    <path d="M 724 1096 L 724 1159 L 562 1159" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round"/>
    <circle cx="562" cy="1159" r="4.0" fill="#059669"/>
    <polygon points="557,1228 567,1228 562,1238" fill="#059669"/>
    <rect x="604" y="1147" width="76" height="23" rx="4" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.2"/>
    <text x="642" y="1163.5" text-anchor="middle" font-size="14.2" font-weight="700" fill="#065f46">meas. r</text>
  </g>
</svg>
'''
    return svg


def _rdbu_hex(val: float, vmax: float = 1.35) -> str:
    """Map a signed scalar into a smooth symmetric blue–near-white–red diverging hex color."""
    t = max(-1.0, min(1.0, float(val) / vmax))
    stops_pos = [
        (0.00, (248, 250, 252)),  # #f8fafc
        (0.35, (252, 165, 165)),  # #fca5a5
        (0.70, (239,  68,  68)),  # #ef4444
        (1.00, (185,  28,  28)),  # #b91c1c
    ]
    stops_neg = [
        (0.00, (248, 250, 252)),  # #f8fafc
        (0.35, (147, 197, 253)),  # #93c5fd
        (0.70, ( 59, 130, 246)),  # #3b82f6
        (1.00, ( 29,  78, 216)),  # #1d4ed8
    ]
    stops = stops_pos if t >= 0.0 else stops_neg
    a = abs(t)
    for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
        if a <= p1 + 1e-12:
            f = 0.0 if p1 == p0 else (a - p0) / (p1 - p0)
            rgb = tuple(int(round(c0[k] + f * (c1[k] - c0[k]))) for k in range(3))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    c = stops[-1][1]
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def _anova_bar_unified_4plus1(x: float, y: float, w: float, active_level: int) -> str:
    """Render 4-component per-domain ANOVA bar supporting all 5 visual cards (d, e, mini-f, g, h):
      active_level=1 (d): Per-domain floor trend 67.8% (blue)
      active_level=2 (e): Remaining non-floor 32.2% (orange + green + purple-to-white fade)
      active_level=3 (f): Within-domain site-pair offset 9.4% (orange)
      active_level=4 (g): Partner main effects 15.5% (green)
      active_level=5 (h): Mutant-pair interaction + noise 7.3% (purple-to-white uncertainty gradient)
    """
    w1 = w * 0.6778
    w2 = w * 0.0941
    w3 = w * 0.1549
    w4 = w - w1 - w2 - w3
    h = 32.0
    op1 = "1.0" if active_level == 1 else "0.32"
    op2 = "1.0" if active_level in (1, 2, 3) else "0.32"
    op3 = "1.0" if active_level in (1, 2, 4) else "0.32"
    op4 = "1.0" if active_level in (1, 2, 5) else "0.36"
    st1 = "#1d4ed8" if op1 == "1.0" else "#cbd5e1"
    st2 = "#c2410c" if op2 == "1.0" else "#cbd5e1"
    st3 = "#047857" if op3 == "1.0" else "#cbd5e1"
    # Always draw a crisp light-grey border around the purple-to-white interaction/noise segment
    # so the white-fading right edge remains cleanly defined against the white card background.
    st4 = "#94a3b8" if op4 == "1.0" else "#cbd5e1"
    sw4 = "1.4" if op4 == "1.0" else "1.1"

    parts = [
        f'<g transform="translate({x:.1f}, {y:.1f})">',
        '  <text x="0" y="-11" class="anova-label">Variance explained:</text>',
        f'  <rect x="0" y="0" width="{w1:.1f}" height="{h:.1f}" fill="#2563eb" opacity="{op1}" stroke="{st1}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1:.1f}" y="0" width="{w2:.1f}" height="{h:.1f}" fill="#ea580c" opacity="{op2}" stroke="{st2}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2:.1f}" y="0" width="{w3:.1f}" height="{h:.1f}" fill="#059669" opacity="{op3}" stroke="{st3}" stroke-width="1.2" rx="3"/>',
        f'  <rect x="{w1+w2+w3:.1f}" y="0" width="{w4:.1f}" height="{h:.1f}" fill="url(#cellNoiseGrad)" opacity="{op4}" stroke="none" rx="3"/>',
        f'  <rect x="{w1+w2+w3:.1f}" y="0" width="{w4:.1f}" height="{h:.1f}" fill="none" stroke="{st4}" stroke-width="{sw4}" rx="3"/>',
    ]
    if active_level == 1:
        parts.append(f'  <text x="{w1/2:.1f}" y="23.0" text-anchor="middle" class="anova-pct">67.8%</text>')
    elif active_level == 2:
        parts.append(f'  <text x="{w:.1f}" y="-11" text-anchor="end" class="anova-pct-above-2">32.2%</text>')
    elif active_level == 3:
        parts.append(f'  <text x="{w1 + w2/2:.1f}" y="-11" text-anchor="middle" class="anova-pct-above-3">9.4%</text>')
    elif active_level == 4:
        parts.append(f'  <text x="{w1 + w2 + w3/2:.1f}" y="-11" text-anchor="middle" class="anova-pct-above-4">15.5%</text>')
    elif active_level == 5:
        parts.append(f'  <text x="{w:.1f}" y="-11" text-anchor="end" class="anova-pct-above">7.3%</text>')
    parts.append('</g>')
    return "\n".join(parts)


def make_epistasis_levels_unified_4plus1() -> str:
    """Generate unified middle-plots 4+1 cards (1388 x 1968) for Main Figure 2 d–h.

    Layout:
      - Full cards (d, e, g; ch=392; h extended to ch_h=452 for x-axis inside card):
          * LEFT   (x=0..450):    Decomposition schematic (with stacked d legends in x=298..442)
          * MIDDLE (x=450..1020): Model labels (x=450..670), horizontal benchmark bars (x=670..968), brackets (x=972..1008)
          * RIGHT  (x=1020..1380): Formula/note, Mean Spearman's ρ box, and aligned Variance explained bar (x=1036..1366)
      - Mini-card (f; ch=198): Intermediate Site-pair centering card (not scored) spanning x=0..1020
        with algebraically consistent RdBu scalar subtraction (M_raw − m_ij = M_c, feeding identically into g and h),
        plus aligned formula pill and 9.4% orange Variance explained bar in the exact right column (x=1036..1366).
    """
    import numpy as np

    W, H = 1388, 1968
    cx, cw = 4, 1380
    ch_full, ch_mini, ch_h = 392, 198, 452
    hh_full, hh_mini = 46, 44
    y_d = 6
    y_e = y_d + ch_full + 32      # 430
    y_f = y_e + ch_full + 32      # 854
    y_g = y_f + ch_mini + 32      # 1084
    y_h = y_g + ch_full + 32      # 1508
    div_l = 450
    div_r = 1020
    xr, wr = 1036, 330
    xc_r = xr + wr // 2           # 1201

    # --- Algebraically exact 4x4 example matrix shared across f (centering), g (partner), and h (double-centered) ---
    col_m = np.array([+0.64, -0.06, +0.26, -0.84], dtype=float)
    row_m = np.array([+0.20, -0.15, -0.10, +0.05], dtype=float)
    M_dc = np.array([
        [+0.55, +0.30, -0.40, -0.45],
        [+0.20, -0.75, +0.55,  0.00],
        [-0.35, -0.45, +0.35, +0.45],
        [-0.40, +0.90, -0.50,  0.00],
    ], dtype=float)
    M_dc -= M_dc.mean(axis=1, keepdims=True)
    M_dc -= M_dc.mean(axis=0, keepdims=True)
    M_c = row_m[:, None] + col_m[None, :] + M_dc
    M_c -= M_c.mean()
    m_scalar = 0.58
    M_raw = M_c + m_scalar
    col_means = M_c.mean(axis=0)

    # Panel d scatter: 3 domain clouds with distinct offsets + per-domain dashed trend lines (218 x 218)
    s1 = 218.0 / 192.0
    dom1_pts = [(26, 126), (44, 140), (62, 102), (80, 118), (96, 80), (114, 92), (132, 54), (152, 66), (168, 34)]
    dom2_pts = [(24, 174), (46, 156), (64, 166), (84, 136), (104, 148), (122, 114), (142, 124), (160, 94), (174, 102)]
    domM_pts = [(28, 146), (50, 124), (70, 136), (90, 104), (110, 112), (128, 76), (146, 86), (164, 52), (176, 62)]
    p1_dots = [
        f'      <line x1="{22*s1:.1f}" y1="{138*s1:.1f}" x2="{172*s1:.1f}" y2="{34*s1:.1f}" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
        f'      <line x1="{20*s1:.1f}" y1="{176*s1:.1f}" x2="{178*s1:.1f}" y2="{94*s1:.1f}" stroke="#d97706" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
        f'      <line x1="{24*s1:.1f}" y1="{152*s1:.1f}" x2="{178*s1:.1f}" y2="{54*s1:.1f}" stroke="#059669" stroke-width="2.0" stroke-dasharray="6,4" opacity="0.75"/>',
    ]
    for px, py in dom1_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#2563eb" opacity="0.88"/>')
    for px, py in dom2_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#f59e0b" opacity="0.88"/>')
    for px, py in domM_pts:
        p1_dots.append(f'      <circle cx="{px*s1:.1f}" cy="{py*s1:.1f}" r="4.5" fill="#10b981" opacity="0.88"/>')
    p1_dots_svg = "\n".join(p1_dots)

    # Panel e: 3 domain-specific floor curves + curve-anchored residual sticks (162 x 162)
    s2 = 162.0 / 184.0
    raw_poly_mid = [
        (16, 40.0), (28, 52.5), (42, 66.5), (56, 80.0), (72, 94.5),
        (90, 109.5), (108, 122.5), (128, 134.8), (148, 144.4), (168, 151.4),
    ]
    poly_mid = " ".join(f"{px*s2:.2f},{py*s2:.2f}" for px, py in raw_poly_mid)
    poly_hi = " ".join(f"{px*s2:.2f},{max(10.0, (py-22.0)*s2):.2f}" for px, py in raw_poly_mid)
    poly_lo = " ".join(f"{px*s2:.2f},{min(156.0, (py+18.0)*s2):.2f}" for px, py in raw_poly_mid)
    dom_sticks = [
        (28, 52.5 - 22.0, -14.0, "#2563eb"),
        (64, 87.2 - 22.0, +16.0, "#2563eb"),
        (114, 126.4 - 22.0, -14.0, "#2563eb"),
        (154, 146.8 - 22.0, +12.0, "#2563eb"),
        (42, 66.5, +15.0, "#10b981"),
        (90, 109.5, -16.0, "#10b981"),
        (138, 139.6, +14.0, "#10b981"),
        (52, 76.0 + 18.0, -15.0, "#f59e0b"),
        (102, 118.0 + 18.0, +14.0, "#f59e0b"),
        (146, 143.5 + 18.0, -13.0, "#f59e0b"),
    ]
    g_sticks, f_sticks = [], []
    sx_f = 162.0 / 184.0
    y0_f = 74.0
    for x0, yc, dy, col in dom_sticks:
        gx, gy1, gy2 = x0 * s2, yc * s2, (yc + dy) * s2
        g_sticks.append(f'      <line x1="{gx:.2f}" y1="{gy1:.2f}" x2="{gx:.2f}" y2="{gy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        g_sticks.append(f'      <circle cx="{gx:.2f}" cy="{gy2:.2f}" r="3.6" fill="{col}"/>')
        fx, fy2 = 12.0 + x0 * sx_f, y0_f + dy * 1.15
        f_sticks.append(f'        <line x1="{fx:.2f}" y1="{y0_f:.2f}" x2="{fx:.2f}" y2="{fy2:.2f}" stroke="{col}" stroke-width="2.1"/>')
        f_sticks.append(f'        <circle cx="{fx:.2f}" cy="{fy2:.2f}" r="3.6" fill="{col}"/>')
    g_sticks_svg = "\n".join(g_sticks)
    f_sticks_svg = "\n".join(f_sticks)

    # Mini-panel f: EXACT RdBu cells for M_raw, constant m_scalar matrix, and M_c = M_raw - m_scalar
    m_hex = _rdbu_hex(m_scalar, vmax=1.35)
    f_raw_cells, f_mean_cells, f_ctr_cells = [], [], []
    for r in range(4):
        for c in range(4):
            f_raw_cells.append(f'          <rect x="{c*15}" y="{r*15}" width="13" height="13" fill="{_rdbu_hex(M_raw[r, c], vmax=1.35)}"/>')
            f_mean_cells.append(f'          <rect x="{c*15}" y="{r*15}" width="13" height="13" fill="{m_hex}"/>')
            f_ctr_cells.append(f'          <rect x="{c*15}" y="{r*15}" width="13" height="13" fill="{_rdbu_hex(M_c[r, c], vmax=1.35)}"/>')
    f_raw_cells_svg = "\n".join(f_raw_cells)
    f_mean_cells_svg = "\n".join(f_mean_cells)
    f_ctr_cells_svg = "\n".join(f_ctr_cells)

    # Panel g: EXACT 4 columns of M_c + their exact column-mean squares (consistent with f!)
    g_col_xs = [74, 119, 164, 209]
    g_cols_svg_parts = []
    for c_idx, gx in enumerate(g_col_xs):
        cm_val = float(col_means[c_idx])
        cm_hex = _rdbu_hex(cm_val, vmax=1.35)
        cm_stroke = "#991b1c" if cm_val > 0.15 else ("#1d4ed8" if cm_val < -0.15 else "#60a5fa")
        g_cols_svg_parts.append(f'      <g transform="translate({gx}, 9)">')
        for r_idx in range(4):
            cell_hex = _rdbu_hex(M_c[r_idx, c_idx], vmax=1.35)
            g_cols_svg_parts.append(
                f'        <rect x="0" y="{r_idx * 17}" width="16" height="16" fill="{cell_hex}" stroke="#334155" stroke-width="0.9"/>'
            )
        g_cols_svg_parts.append('        <line x1="8" y1="69" x2="8" y2="81" stroke="#475569" stroke-width="1.6"/>')
        g_cols_svg_parts.append('        <polygon points="4.5,79 11.5,79 8,85" fill="#475569"/>')
        g_cols_svg_parts.append(f'        <rect x="0" y="87" width="16" height="16" rx="2" fill="{cm_hex}" stroke="{cm_stroke}" stroke-width="1.2"/>')
        g_cols_svg_parts.append('      </g>')
    g_cols_svg = "\n".join(g_cols_svg_parts)

    # Panel g bottom subplot: exact proportional offset arrows + squares for col_means
    g_bot_xs = [82, 127, 172, 217]
    g_bot_parts = []
    y_zero = 46.0
    px_per_unit = 36.0
    for c_idx, bx in enumerate(g_bot_xs):
        cm_val = float(col_means[c_idx])
        cm_hex = _rdbu_hex(cm_val, vmax=1.35)
        cm_stroke = "#991b1c" if cm_val > 0.15 else ("#1d4ed8" if cm_val < -0.15 else "#60a5fa")
        y_center = y_zero - cm_val * px_per_unit
        y_box = max(5.0, min(63.0, y_center - 8.0))
        g_bot_parts.append(f'      <g transform="translate({bx}, 0)">')
        if cm_val > 0.15:
            y_tip = y_box + 16.0
            g_bot_parts.append(f'        <line x1="0" y1="{y_zero:.1f}" x2="0" y2="{y_tip + 5:.1f}" stroke="#dc2626" stroke-width="2.0"/>')
            g_bot_parts.append(f'        <polygon points="-4,{y_tip + 7:.1f} 4,{y_tip + 7:.1f} 0,{y_tip:.1f}" fill="#dc2626"/>')
        elif cm_val < -0.15:
            y_tip = y_box
            g_bot_parts.append(f'        <line x1="0" y1="{y_zero:.1f}" x2="0" y2="{y_tip - 5:.1f}" stroke="#2563eb" stroke-width="2.0"/>')
            g_bot_parts.append(f'        <polygon points="-4,{y_tip - 7:.1f} 4,{y_tip - 7:.1f} 0,{y_tip:.1f}" fill="#2563eb"/>')
        g_bot_parts.append(f'        <rect x="-8" y="{y_box:.1f}" width="16" height="16" rx="2" fill="{cm_hex}" stroke="{cm_stroke}" stroke-width="1.2"/>')
        g_bot_parts.append(f'        <text x="0" y="102" text-anchor="middle" class="small-label" font-weight="700">b<tspan dy="3" font-size="14.5">{c_idx + 1}</tspan></text>')
        g_bot_parts.append('      </g>')
    g_bot_svg = "\n".join(g_bot_parts)

    # Panel h: EXACT double-centered M_dc = M_c - row_means - col_means (vmax=0.95 for crisp contrast!)
    p5_cells_big, p5_cells_small = [], []
    for r in range(4):
        for c in range(4):
            col = _rdbu_hex(M_dc[r, c], vmax=0.95)
            p5_cells_big.append(f'          <rect x="{c*24}" y="{r*24}" width="21" height="21" fill="{col}"/>')
            p5_cells_small.append(f'          <rect x="{c*18}" y="{r*18}" width="16" height="16" fill="{col}"/>')
    p5_cells_big_svg = "\n".join(p5_cells_big)
    p5_cells_small_svg = "\n".join(p5_cells_small)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="'Liberation Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif">
  <defs>
    <style>
      .bg {{ fill: #ffffff; }}
      .panel-card {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.8; rx: 12; }}
      .panel-card-mini {{ fill: #ffffff; stroke: #fdba74; stroke-width: 1.8; rx: 12; }}
      .hdr-1 {{ fill: #f1f5f9; stroke: #cbd5e1; stroke-width: 1.6; }}
      .hdr-2 {{ fill: #eff6ff; stroke: #93c5fd; stroke-width: 1.6; }}
      .hdr-3 {{ fill: #fff7ed; stroke: #fdba74; stroke-width: 1.6; }}
      .hdr-4 {{ fill: #ecfdf5; stroke: #6ee7b7; stroke-width: 1.6; }}
      .hdr-5 {{ fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.6; }}
      .title-text {{ font-size: 23.6px; font-weight: 700; fill: #0f172a; }}
      .desc-text {{ font-size: 21.0px; font-weight: 500; fill: #475569; }}
      .step-box {{ rx: 7; stroke-width: 1.5; }}
      .step-title {{ font-size: 21.0px; font-weight: 700; }}
      .box-title {{ font-size: 21.0px; font-weight: 700; fill: #1e293b; }}
      .axis-label {{ font-size: 21.0px; font-weight: 600; fill: #334155; }}
      .small-label {{ font-size: 21.0px; font-weight: 500; fill: #334155; }}
      .formula-text {{ font-size: 21.0px; font-weight: 600; fill: #0f172a; }}
      .rho-box {{ fill: #f8fafc; stroke: #94a3b8; stroke-width: 1.5; rx: 8; }}
      .rho-top {{ font-size: 21.0px; font-weight: 600; fill: #475569; }}
      .rho-bot {{ font-size: 21.0px; font-weight: 700; fill: #0f172a; }}
      .anova-label {{ font-size: 21.0px; font-weight: 600; fill: #334155; }}
      .anova-pct {{ font-size: 21.0px; font-weight: 700; fill: #ffffff; }}
      .anova-pct-above {{ font-size: 21.0px; font-weight: 700; fill: #5b21b6; }}
      .anova-pct-above-2 {{ font-size: 21.0px; font-weight: 700; fill: #1e3a8a; }}
      .anova-pct-above-3 {{ font-size: 21.0px; font-weight: 700; fill: #c2410c; }}
      .anova-pct-above-4 {{ font-size: 21.0px; font-weight: 700; fill: #047857; }}
      .divider {{ stroke: #cbd5e1; stroke-width: 1.5; stroke-dasharray: 5,4; }}
    </style>
    <!-- Purple-to-white uncertainty gradient highlighting the 3.4-5.1% assay noise floor inside the 7.3% interaction slice -->
    <linearGradient id="cellNoiseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="28%" stop-color="#7c3aed"/>
      <stop offset="68%" stop-color="#e9d5ff"/>
      <stop offset="100%" stop-color="#ffffff"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" class="bg"/>

  <!-- ================= SUBFIGURE d: LEVEL 1 (RAW NON-ADDITIVITY) ================= -->
  <g transform="translate({cx}, {y_d})">
    <rect x="0" y="0" width="{cw}" height="{ch_full}" class="panel-card"/>
    <path d="M 0,{hh_full} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh_full} Z" class="hdr-1"/>
    <text x="18" y="32" class="title-text">Raw non-additivity</text>
    <text x="{cw-18}" y="32" text-anchor="end" class="desc-text">Per-domain correlation on raw epistasis</text>
    <!-- Stepped divider wraps bar-chart legend (top, x=286..468) onto bar-plot side, Domain legend (bottom) onto scatter side -->
    <path d="M 286,56 L 286,178 L {div_l},178 L {div_l},{ch_full-12}" fill="none" class="divider"/>
    <line x1="{div_r}" y1="56" x2="{div_r}" y2="{ch_full-12}" class="divider"/>

    <!-- Square scatter plot (218 x 218) on left -->
    <g transform="translate(52, 84)">
      <rect x="0" y="0" width="218" height="218" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" rx="5"/>
      <line x1="0" y1="218" x2="218" y2="218" stroke="#475569" stroke-width="1.8"/>
      <line x1="0" y1="0" x2="0" y2="218" stroke="#475569" stroke-width="1.8"/>
{p1_dots_svg}
      <text x="109" y="250" text-anchor="middle" class="axis-label">Predicted δΔΔG</text>
      <text x="-109" y="-16" transform="rotate(-90)" text-anchor="middle" class="axis-label">Observed δΔΔG</text>
    </g>

    <!-- Domain legend stacked directly beneath bar-chart legend pocket (x=298..444, y=190..288) -->
    <g transform="translate(298, 190)">
      <rect x="0" y="0" width="146" height="98" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <circle cx="15" cy="22" r="4.5" fill="#2563eb"/><text x="28" y="29" font-size="21.0" font-weight="500" fill="#334155">Domain 1</text>
      <circle cx="15" cy="49" r="4.5" fill="#f59e0b"/><text x="28" y="56" font-size="21.0" font-weight="500" fill="#334155">Domain 2</text>
      <circle cx="15" cy="76" r="4.5" fill="#10b981"/><text x="28" y="83" font-size="21.0" font-weight="500" fill="#334155">Domain M</text>
    </g>

    <!-- RIGHT COLUMN: Formula + Spearman + Variance explained (x=1036..1366, w=330) -->
    <text x="{xc_r}" y="98" text-anchor="middle" class="axis-label">Raw departure from additivity</text>
    <text x="{xc_r}" y="130" text-anchor="middle" class="formula-text">δΔΔG = ΔΔG<tspan dy="4" font-size="14.5">AB</tspan><tspan dy="-4" dx="3">− (ΔΔG</tspan><tspan dy="4" font-size="14.5">A</tspan><tspan dy="-4" dx="3">+ ΔΔG</tspan><tspan dy="4" font-size="14.5">B</tspan><tspan dy="-4">)</tspan></text>
    <g transform="translate({xr}, 168)">
      <rect x="0" y="0" width="{wr}" height="78" class="rho-box"/>
      <text x="{wr/2:.1f}" y="32" text-anchor="middle" class="rho-top">Within each domain, avg:</text>
      <text x="{wr/2:.1f}" y="61" text-anchor="middle" class="rho-bot">Mean Spearman's ρ</text>
    </g>
    {_anova_bar_unified_4plus1(xr, 326, wr, 1)}
  </g>

  <!-- ================= SUBFIGURE e: LEVEL 2 (FLOOR-CORRECTED EPISTASIS) ================= -->
  <g transform="translate({cx}, {y_e})">
    <rect x="0" y="0" width="{cw}" height="{ch_full}" class="panel-card"/>
    <path d="M 0,{hh_full} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh_full} Z" class="hdr-2"/>
    <text x="18" y="32" class="title-text" fill="#1d4ed8">Floor-corrected epistasis</text>
    <text x="{cw-18}" y="32" text-anchor="end" class="desc-text">Per-domain assay floor subtraction</text>
    <line x1="{div_l}" y1="56" x2="{div_l}" y2="{ch_full-12}" class="divider"/>
    <line x1="{div_r}" y1="56" x2="{div_r}" y2="{ch_full-12}" class="divider"/>

    <!-- Square Per-domain curve box (162 x 162) -->
    <g transform="translate(44, 102)">
      <text x="81" y="-12" text-anchor="middle" class="box-title">Per-domain E<tspan dy="3" font-size="14">d</tspan><tspan dy="-3">[δΔΔG | x]</tspan></text>
      <rect x="0" y="0" width="162" height="162" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="5"/>
      <line x1="0" y1="162" x2="162" y2="162" stroke="#475569" stroke-width="1.7"/>
      <line x1="0" y1="0" x2="0" y2="162" stroke="#475569" stroke-width="1.7"/>
{g_sticks_svg}
      <polyline points="{poly_hi}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="{poly_mid}" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="{poly_lo}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="81" y="191" text-anchor="middle" font-size="21.0" font-weight="600" fill="#334155">ΔG<tspan dy="3" font-size="14.5">add</tspan><tspan dy="-3" dx="4">(meas.)</tspan></text>
      <text x="81" y="219" text-anchor="middle" font-size="21.0" font-weight="600" fill="#334155">ΣΔΔG' (pred.)</text>
      <text x="-81" y="-15" transform="rotate(-90)" text-anchor="middle" class="axis-label">δΔΔG</text>
    </g>

    <!-- Rightward blue arrow to Flattened residuals -->
    <line x1="212" y1="183" x2="238" y2="183" stroke="#1d4ed8" stroke-width="2.5"/>
    <polygon points="235,178 245,183 235,188" fill="#1d4ed8"/>

    <!-- Flattened residuals (r, r') box (186 x 148, x=248..434) -->
    <g transform="translate(248, 112)">
      <text x="93" y="-12" text-anchor="middle" class="box-title" fill="#1e3a8a">Flattened (r, r')</text>
      <rect x="0" y="0" width="186" height="148" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" rx="5"/>
      <line x1="0" y1="148" x2="186" y2="148" stroke="#475569" stroke-width="1.5"/>
      <line x1="0" y1="0" x2="0" y2="148" stroke="#475569" stroke-width="1.5"/>
      <line x1="24" y1="74" x2="178" y2="74" stroke="#1e293b" stroke-width="2.1" stroke-dasharray="5,3"/>
      <text x="19" y="81" text-anchor="end" font-size="21.0" font-weight="700" fill="#334155">0</text>
{f_sticks_svg}
    </g>

    <!-- RIGHT COLUMN: Formula + Spearman + Variance explained (x=1036..1366, w=330) -->
    <rect x="{xr}" y="72" width="{wr}" height="74" class="step-box" fill="#eff6ff" stroke="#93c5fd"/>
    <text x="{xc_r}" y="101" text-anchor="middle" font-size="21.0" font-weight="700" fill="#1e3a8a">r = δΔΔG − E<tspan dy="3" font-size="14.5">d</tspan><tspan dy="-3">[δΔΔG | ΔG</tspan><tspan dy="3" font-size="14.5">add</tspan><tspan dy="-3">]</tspan></text>
    <text x="{xc_r}" y="133" text-anchor="middle" font-size="21.0" font-weight="700" fill="#1e3a8a">r' = δΔΔG' − E<tspan dy="3" font-size="14.5">d</tspan><tspan dy="-3">[δΔΔG' | ΣΔΔG']</tspan></text>

    <g transform="translate({xr}, 168)">
      <rect x="0" y="0" width="{wr}" height="78" class="rho-box"/>
      <text x="{wr/2:.1f}" y="32" text-anchor="middle" class="rho-top">Within each domain, avg:</text>
      <text x="{wr/2:.1f}" y="61" text-anchor="middle" class="rho-bot">Mean Spearman's ρ</text>
    </g>
    {_anova_bar_unified_4plus1(xr, 326, wr, 2)}
  </g>

  <!-- ================= MINI SUBFIGURE f: SITE-PAIR CENTERING (INTERMEDIATE STEP) ================= -->
  <g transform="translate({cx}, {y_f})">
    <rect x="0" y="0" width="{cw}" height="{ch_mini}" class="panel-card-mini"/>
    <path d="M 0,{hh_mini} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh_mini} Z" class="hdr-3"/>
    <text x="18" y="31" class="title-text" fill="#c2410c">Site-pair centering</text>
    <!-- Header gap x=240..292 left clear for blue e->f arrow at x=266 -->
    <text x="298" y="31" class="desc-text">·  Subtract pair scalar mean (i, j) per domain</text>
    <text x="{cw-18}" y="31" text-anchor="end" font-size="21.0" font-style="italic" font-weight="600" fill="#9a3412">Intermediate step (not scored)</text>
    <line x1="{div_r}" y1="54" x2="{div_r}" y2="{ch_mini-10}" class="divider"/>

    <!-- Box 1: Uncentered site-pair matrix M_raw (x=20..312, y=58..184, h=126) -->
    <g transform="translate(20, 58)">
      <rect x="0" y="0" width="292" height="126" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <text x="146" y="21" text-anchor="middle" class="box-title">Site-pair matrix (r)</text>
      <g transform="translate(124, 58)">
        <rect x="8" y="-6" width="64" height="64" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.0"/>
        <rect x="4" y="-3" width="64" height="64" fill="#ffffff" stroke="#94a3b8" stroke-width="1.0"/>
        <rect x="0" y="0" width="64" height="64" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
        <g transform="translate(3, 3)">
{f_raw_cells_svg}
        </g>
        <text x="32" y="-13" text-anchor="middle" font-size="21.0" font-weight="600" fill="#475569">site j</text>
        <text x="-32" y="-12" transform="rotate(-90)" text-anchor="middle" font-size="21.0" font-weight="600" fill="#475569">site i</text>
      </g>
    </g>

    <!-- Big minus operator -->
    <text x="342" y="133" text-anchor="middle" font-size="38" font-weight="700" fill="#c2410c">−</text>

    <!-- Box 2: Constant scalar pair-mean matrix m_ij (x=370..618, y=58..184, h=126) -->
    <g transform="translate(370, 58)">
      <rect x="0" y="0" width="248" height="126" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5" rx="6"/>
      <text x="124" y="23" text-anchor="middle" class="step-title" fill="#9a3412">Scalar mean (m<tspan dy="3" font-size="14.5">ij</tspan><tspan dy="-3">)</tspan></text>
      <g transform="translate(24, 46)">
        <rect x="0" y="0" width="64" height="64" fill="#ffffff" stroke="#9a3412" stroke-width="1.4"/>
        <g transform="translate(3, 3)">
{f_mean_cells_svg}
        </g>
        <text x="76" y="27" font-size="21.0" font-weight="600" fill="#7c2d12">constant</text>
        <text x="76" y="54" font-size="21.0" font-weight="600" fill="#7c2d12">offset</text>
      </g>
    </g>

    <!-- Big equals operator -->
    <text x="648" y="133" text-anchor="middle" font-size="36" font-weight="700" fill="#c2410c">=</text>

    <!-- Box 3: Site-pair-centered matrix M_c = M_raw - m_ij (x=676..1000, y=58..184, h=126) -->
    <g transform="translate(676, 58)">
      <rect x="0" y="0" width="324" height="126" fill="#f8fafc" stroke="#fdba74" stroke-width="1.5" rx="6"/>
      <text x="162" y="23" text-anchor="middle" class="step-title" fill="#9a3412">Centered matrix (r<tspan dy="3" font-size="14.5">c</tspan><tspan dy="-3">)</tspan></text>
      <g transform="translate(32, 46)">
        <rect x="8" y="-6" width="64" height="64" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.0"/>
        <rect x="4" y="-3" width="64" height="64" fill="#ffffff" stroke="#94a3b8" stroke-width="1.0"/>
        <rect x="0" y="0" width="64" height="64" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
        <g transform="translate(3, 3)">
{f_ctr_cells_svg}
        </g>
        <!-- Arrow to white square (= 0 pair mean) -->
        <line x1="74" y1="32" x2="106" y2="32" stroke="#64748b" stroke-width="2.0"/>
        <polygon points="103,27.5 112,32 103,36.5" fill="#64748b"/>
        <rect x="118" y="17" width="28" height="28" rx="4" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>
        <text x="154" y="38" font-size="21.0" font-weight="700" fill="#334155">= 0</text>
        <text x="156" y="69" text-anchor="middle" font-size="21.0" font-weight="600" fill="#64748b">pair mean</text>
      </g>
    </g>

    <!-- RIGHT COLUMN (aligned to x=1036..1366, w=330 matching d, e, g, h!) -->
    <rect x="{xr}" y="58" width="{wr}" height="46" class="step-box" fill="#fff7ed" stroke="#fdba74"/>
    <text x="{xc_r}" y="89" text-anchor="middle" font-size="21.0" font-weight="700" fill="#9a3412">r<tspan dy="3" font-size="14.5">c</tspan><tspan dy="-3" dx="4">= r − m</tspan><tspan dy="3" font-size="14.5">ij</tspan><tspan dy="-3" dx="10">(same for r')</tspan></text>
    {_anova_bar_unified_4plus1(xr, 152, wr, 3)}
  </g>

  <!-- ================= SUBFIGURE g: LEVEL 3 (PARTNER LEVEL) ================= -->
  <g transform="translate({cx}, {y_g})">
    <rect x="0" y="0" width="{cw}" height="{ch_full}" class="panel-card"/>
    <path d="M 0,{hh_full} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh_full} Z" class="hdr-4"/>
    <text x="18" y="32" class="title-text" fill="#047857">Partner level</text>
    <text x="{cw-18}" y="32" text-anchor="end" class="desc-text">Average offset caused by partner identity</text>
    <line x1="{div_l}" y1="56" x2="{div_l}" y2="{ch_full-12}" class="divider"/>
    <line x1="{div_r}" y1="56" x2="{div_r}" y2="{ch_full-12}" class="divider"/>

    <!-- TOP SUBPLOT: Exact columns of centered matrix M_c from f -> column means (x=122..380, w=258) -->
    <g transform="translate(122, 68)">
      <rect x="0" y="0" width="258" height="120" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <text x="56" y="50" text-anchor="end" class="axis-label">site i</text>
{g_cols_svg}
    </g>

    <line x1="251" y1="190" x2="251" y2="208" stroke="#475569" stroke-width="2.0"/>
    <polygon points="246.5,206 255.5,206 251,214" fill="#475569"/>

    <!-- Y-axis label left of bottom subplot (right-aligned at x=116 with comfortable left card margin) -->
    <text x="116" y="250" text-anchor="end" font-size="21.0" font-weight="600" fill="#334155">Offset over</text>
    <text x="116" y="277" text-anchor="end" font-size="21.0" font-weight="600" fill="#334155">site i</text>
    <text x="116" y="304" text-anchor="end" font-size="21.0" font-weight="600" fill="#334155">mutants</text>

    <!-- BOTTOM SUBPLOT: Exact proportional partner offsets b1..b4 (x=122..380, w=258) -->
    <g transform="translate(122, 218)">
      <rect x="0" y="0" width="258" height="114" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <line x1="42" y1="46" x2="244" y2="46" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
      <text x="36" y="52" text-anchor="end" class="small-label" font-weight="700">0</text>
      <line x1="42" y1="9" x2="42" y2="82" stroke="#475569" stroke-width="1.6"/>
{g_bot_svg}
    </g>
    <text x="251" y="362" text-anchor="middle" class="axis-label">Partner identity at site j</text>

    <!-- RIGHT COLUMN: Note + Spearman + Variance explained (x=1036..1366, w=330) -->
    <rect x="{xr}" y="74" width="{wr}" height="56" class="step-box" fill="#ecfdf5" stroke="#6ee7b7"/>
    <text x="{xc_r}" y="110" text-anchor="middle" font-size="21.0" font-weight="700" fill="#065f46">Row &amp; col offsets (2-way OLS)</text>
    <g transform="translate({xr}, 168)">
      <rect x="0" y="0" width="{wr}" height="78" class="rho-box"/>
      <text x="{wr/2:.1f}" y="32" text-anchor="middle" class="rho-top">Within each domain, avg:</text>
      <text x="{wr/2:.1f}" y="61" text-anchor="middle" class="rho-bot">Mean Spearman's ρ</text>
    </g>
    {_anova_bar_unified_4plus1(xr, 326, wr, 4)}
  </g>

  <!-- ================= SUBFIGURE h: LEVEL 4 (MUTANT INTERACTION LEVEL) ================= -->
  <g transform="translate({cx}, {y_h})">
    <rect x="0" y="0" width="{cw}" height="{ch_h}" class="panel-card"/>
    <path d="M 0,{hh_full} L 0,12 Q 0,0 12,0 L {cw-12},0 Q {cw},0 {cw},12 L {cw},{hh_full} Z" class="hdr-5"/>
    <text x="18" y="32" font-size="21.2" font-weight="700" fill="#6d28d9">Mutant interaction (finest; noisy)</text>
    <text x="{cw-18}" y="32" text-anchor="end" class="desc-text">Mutant-pair-specific effects</text>
    <line x1="{div_l}" y1="56" x2="{div_l}" y2="{ch_h-12}" class="divider"/>
    <line x1="{div_r}" y1="56" x2="{div_r}" y2="{ch_h-12}" class="divider"/>

    <g transform="translate(14, 76)">
      <rect x="0" y="0" width="424" height="40" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
      <text x="212" y="27" text-anchor="middle" class="step-title" fill="#5b21b6">Double-centered interactions</text>
    </g>
    <line x1="125" y1="118" x2="125" y2="140" stroke="#475569" stroke-width="2.0"/>
    <polygon points="120.5,138 129.5,138 125,146" fill="#475569"/>

    <!-- SUBPLOT 1: Exact double-centered 4x4 matrix M_dc = M_c - row - col (x=14..236) -->
    <g transform="translate(14, 150)">
      <rect x="0" y="0" width="222" height="212" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" rx="6"/>
      <text x="111" y="28" text-anchor="middle" class="box-title">Row &amp; col means = 0</text>
      <g transform="translate(16, 46)">
        <rect x="0" y="0" width="99" height="99" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>
        <g transform="translate(3, 3)">
{p5_cells_big_svg}
        </g>
        <g transform="translate(103, 3)">
          <line x1="0" y1="10.5" x2="13" y2="10.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,7.5 17,10.5 11,13.5" fill="#64748b"/>
          <line x1="0" y1="34.5" x2="13" y2="34.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,31.5 17,34.5 11,37.5" fill="#64748b"/>
          <line x1="0" y1="58.5" x2="13" y2="58.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,55.5 17,58.5 11,61.5" fill="#64748b"/>
          <line x1="0" y1="82.5" x2="13" y2="82.5" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="11,79.5 17,82.5 11,85.5" fill="#64748b"/>
          <rect x="20" y="0" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="24" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="48" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="20" y="72" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <text x="46" y="53" class="axis-label">= 0</text>
        </g>
        <g transform="translate(3, 103)">
          <line x1="10.5" y1="0" x2="10.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="7.5,10 13.5,10 10.5,16" fill="#64748b"/>
          <line x1="34.5" y1="0" x2="34.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="31.5,10 37.5,10 34.5,16" fill="#64748b"/>
          <line x1="58.5" y1="0" x2="58.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="55.5,10 61.5,10 58.5,16" fill="#64748b"/>
          <line x1="82.5" y1="0" x2="82.5" y2="12" stroke="#64748b" stroke-width="1.5"/>
          <polygon points="79.5,10 85.5,10 82.5,16" fill="#64748b"/>
          <rect x="0" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="24" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="48" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <rect x="72" y="19" width="21" height="21" fill="#ffffff" stroke="#475569" stroke-width="1.2"/>
          <text x="100" y="36" class="axis-label">= 0</text>
        </g>
      </g>
    </g>

    <line x1="238" y1="256" x2="248" y2="256" stroke="#475569" stroke-width="2.0"/>
    <polygon points="245,251.5 253,256 245,260.5" fill="#475569"/>

    <!-- SUBPLOT 2: Cells per domain (x=254..438) -->
    <g transform="translate(254, 150)">
      <rect x="0" y="0" width="184" height="212" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4" rx="6"/>
      <text x="92" y="28" text-anchor="middle" class="step-title" fill="#5b21b6">Cells per domain</text>
      <g transform="translate(8, 82)">
        <rect x="10" y="-10" width="74" height="74" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
        <rect x="5" y="-5" width="74" height="74" fill="#ffffff" stroke="#94a3b8" stroke-width="1.1"/>
        <rect x="0" y="0" width="74" height="74" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
        <g transform="translate(2, 2)">
{p5_cells_small_svg}
        </g>
      </g>
      <line x1="87" y1="120" x2="100" y2="120" stroke="#5b21b6" stroke-width="2.0"/>
      <polygon points="97,115.5 105,120 97,124.5" fill="#5b21b6"/>
      <g transform="translate(106, 52)">
        <rect x="4" y="4" width="15" height="15" fill="{_rdbu_hex(M_dc[0, 0], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-14 11 11)"/>
        <rect x="25" y="2" width="15" height="15" fill="{_rdbu_hex(M_dc[1, 1], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(18 32 9)"/>
        <rect x="46" y="10" width="15" height="15" fill="{_rdbu_hex(M_dc[0, 1], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-8 53 17)"/>
        <rect x="0" y="36" width="15" height="15" fill="{_rdbu_hex(M_dc[0, 2], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(22 7 43)"/>
        <rect x="18" y="30" width="15" height="15" fill="{_rdbu_hex(M_dc[1, 3], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-12 25 37)"/>
        <rect x="36" y="36" width="15" height="15" fill="{_rdbu_hex(M_dc[3, 1], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(15 43 43)"/>
        <rect x="52" y="34" width="15" height="15" fill="{_rdbu_hex(M_dc[3, 2], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-19 59 41)"/>
        <rect x="6" y="70" width="15" height="15" fill="{_rdbu_hex(M_dc[1, 2], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-9 13 77)"/>
        <rect x="25" y="64" width="15" height="15" fill="{_rdbu_hex(M_dc[2, 1], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(25 32 71)"/>
        <rect x="46" y="70" width="15" height="15" fill="{_rdbu_hex(M_dc[2, 0], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-16 53 77)"/>
        <rect x="2" y="106" width="15" height="15" fill="{_rdbu_hex(M_dc[0, 3], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(11 9 113)"/>
        <rect x="19" y="102" width="15" height="15" fill="{_rdbu_hex(M_dc[2, 2], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-21 26 109)"/>
        <rect x="36" y="110" width="15" height="15" fill="{_rdbu_hex(M_dc[2, 3], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(9 43 117)"/>
        <rect x="52" y="100" width="15" height="15" fill="{_rdbu_hex(M_dc[3, 0], 0.95)}" stroke="#334155" stroke-width="0.95" transform="rotate(-12 59 107)"/>
      </g>
    </g>

    <!-- RIGHT COLUMN: Explicit Meas vs Pred input box + Spearman + Est. noise + Variance bar (x=1036..1366, w=330) -->
    <rect x="{xr}" y="70" width="{wr}" height="72" class="step-box" fill="#f5f3ff" stroke="#c4b5fd"/>
    <text x="{xc_r}" y="99" text-anchor="middle" font-size="21.0" font-weight="700" fill="#5b21b6">Meas. input: <tspan fill="#1d4ed8">floor-corr. r</tspan></text>
    <text x="{xc_r}" y="130" text-anchor="middle" font-size="21.0" font-weight="700" fill="#5b21b6">Pred. input: raw δΔΔG'</text>
    <g transform="translate({xr}, 164)">
      <rect x="0" y="0" width="{wr}" height="78" class="rho-box"/>
      <text x="{wr/2:.1f}" y="32" text-anchor="middle" class="rho-top">Within each domain, avg:</text>
      <text x="{wr/2:.1f}" y="61" text-anchor="middle" class="rho-bot">Mean Spearman's ρ</text>
    </g>
    <g transform="translate({xr}, 274)">
      <rect x="0" y="2" width="26" height="16" rx="3" fill="url(#cellNoiseGrad)" stroke="#94a3b8" stroke-width="1.35"/>
      <text x="34" y="17" font-size="21.0" font-weight="600" fill="#334155">Assay noise: 3.4–5.1%</text>
    </g>
    {_anova_bar_unified_4plus1(xr, 344, wr, 5)}
  </g>

  <!-- ================= INTER-SUBFIGURE ARROWS ================= -->
  <g transform="translate({cx}, 0)">
    <!-- e (Flattened residuals bottom: x=341, y=430+260=690) -> f (Site-pair matrix top: x=266, y=854+58=912), passing through blank f header gap x=240..292 -->
    <path d="M 341 690 L 341 838 L 266 838 L 266 904" fill="none" stroke="#2563eb" stroke-width="2.6" stroke-linejoin="round"/>
    <polygon points="261,902 271,902 266,912" fill="#2563eb"/>

    <!-- f (Centered matrix bottom: x=838, y=854+184=1038) -> g (Top 4-col matrix top: x=251, y=1084+68=1152), passing through blank g header gap x=175..640 -->
    <path d="M 838 1038 L 838 1068 L 251 1068 L 251 1144" fill="none" stroke="#ea580c" stroke-width="2.6" stroke-linejoin="round"/>
    <polygon points="246,1142 256,1142 251,1152" fill="#ea580c"/>

    <!-- g (Top matrix right edge: x=380, y=1084+128=1212 AND Bottom plot right edge: x=380, y=1084+275=1359) -> h (Double-centered banner top-right: x=406, y=1508+76=1584), 100% left of div_l=450 -->
    <path d="M 380 1212 L 406 1212 L 406 1576" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round"/>
    <path d="M 380 1359 L 406 1359" fill="none" stroke="#059669" stroke-width="2.6"/>
    <circle cx="406" cy="1359" r="4.0" fill="#059669"/>
    <polygon points="401,1574 411,1574 406,1584" fill="#059669"/>
    <!-- Blue meas. r pill linking back to blue floor-corrected residual r in Panel e, cleanly left of div_l=450 -->
    <rect x="352" y="1477" width="96" height="30" rx="5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
    <text x="400" y="1499.5" text-anchor="middle" font-size="21.0" font-weight="700" fill="#1d4ed8">meas. r</text>
  </g>
</svg>
'''
    return svg


def main() -> None:
    import sys
    out_dir = Path(__file__).resolve().parent
    if "--all" in sys.argv:
        out_svg = out_dir / "epistasis_levels_5panel_anova.svg"
        out_svg.write_text(make_epistasis_levels_5panel_anova(), encoding="utf-8")
        print(f"Generated {out_svg}")
        out_row_svg = out_dir / "epistasis_levels_5row_anova.svg"
        out_row_svg.write_text(make_epistasis_levels_5row_anova(), encoding="utf-8")
        print(f"Generated {out_row_svg}")
        out_unified5 = out_dir / "epistasis_levels_unified_5row.svg"
        out_unified5.write_text(make_epistasis_levels_unified_5row(), encoding="utf-8")
        print(f"Generated {out_unified5}")
        out_unified4 = out_dir / "epistasis_levels_unified_4row.svg"
        out_unified4.write_text(make_epistasis_levels_unified_4row(), encoding="utf-8")
        print(f"Generated {out_unified4}")
    out_4p1 = out_dir / "epistasis_levels_unified_4plus1.svg"
    out_4p1.write_text(make_epistasis_levels_unified_4plus1(), encoding="utf-8")
    print(f"Generated {out_4p1}")


if __name__ == "__main__":
    main()
