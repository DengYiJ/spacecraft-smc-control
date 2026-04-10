function robust_mu_analysis()
%ROBUST_MU_ANALYSIS Paper-like reconstruction of Fig. 12.
%
% The paper image shows a qualitative comparison between:
% - left column: linearized closed-loop model,
% - right column: nonlinear extension with additional local uncertainty.
%
% This implementation follows Section 4.3 / 5.3 as closely as possible from
% the available formulas and the paper text:
%   Eq. (61)  linearized attitude-error dynamics
%   Eq. (62)  linearized SMC action inside the boundary layer
%   Eq. (64)  dynamic nonlinear uncertainty bound Delta_nld
%   Eq. (65)  saturation/disturbance uncertainty bound Delta_sat
%   Eq. (66)  additive uncertainty extension
%
% Important note:
% the exact Simulink/LFT wiring used by the authors is not published in the
% article. To reproduce the *shape* of Fig. 12, the nonlinear uncertainty is
% modeled as a structured channel injected in the angular-rate-error dynamics,
% which is the least-ambiguous interpretation of Eq. (66) from the OCR text.

cfg = make_config();
result_dir = fullfile(pwd, "result");
if ~exist(result_dir, "dir")
    mkdir(result_dir);
end

fprintf("Running paper-like mu-analysis reconstruction...\n");

[linear_rows, nonlinear_rows] = compute_all_rows(cfg);

candidate_cfg = cfg;
candidate_cfg.frequency_rad_s = logspace(-2, 0, 44);
candidate_cfg.frequency_limits = [1.0e-2, 1.0e0];
candidate_linear_rows = compute_candidate_linear_rows(candidate_cfg);
[~, candidate_nonlinear_rows] = compute_all_rows(candidate_cfg);

plot_combined_figure(cfg, linear_rows, nonlinear_rows, ...
    fullfile(result_dir, "fig12_like_mu_analysis.png"));
plot_single_column_figure(cfg, linear_rows, "Linearized system", ...
    fullfile(result_dir, "fig12_lowfreq_linearized.png"));
plot_single_column_figure(cfg, nonlinear_rows, "With non-linearities", ...
    fullfile(result_dir, "fig12_lowfreq_nonlinear.png"));
plot_combined_figure(candidate_cfg, candidate_linear_rows, candidate_nonlinear_rows, ...
    fullfile(result_dir, "fig12_like_mu_analysis_candidate_linearized.png"));

summary = build_summary(cfg, linear_rows, nonlinear_rows);
save(fullfile(result_dir, "mu_analysis_results.mat"), ...
    "cfg", "linear_rows", "nonlinear_rows", "summary");
write_summary_json(summary, fullfile(result_dir, "mu_analysis_summary.json"));

fprintf("Saved mu-analysis outputs:\n");
fprintf("  %s\n", fullfile(result_dir, "fig12_like_mu_analysis.png"));
fprintf("  %s\n", fullfile(result_dir, "fig12_lowfreq_linearized.png"));
fprintf("  %s\n", fullfile(result_dir, "fig12_lowfreq_nonlinear.png"));
fprintf("  %s\n", fullfile(result_dir, "fig12_like_mu_analysis_candidate_linearized.png"));
fprintf("  %s\n", fullfile(result_dir, "mu_analysis_summary.json"));
end


function cfg = make_config()
cfg = struct();

cfg.I_star = [30 -3 0; -3 30 -2; 0 -2 40];
cfg.gamma = 2.0e-4;
cfg.lambda = 0.01;
cfg.sigma_bar = 5.0e-4;
cfg.h_bar = 0.1968;
cfg.delta_nl_total_bar_paper = 0.5816;

cfg.Lambda = cfg.lambda * eye(3);
cfg.frequency_rad_s = logspace(-2, 1, 44);
cfg.frequency_limits = [1.0e-2, 1.0e1];

% Eq. (64) from the OCR text:
% ||Delta_nld||_inf = ||I*^{-1}||_inf * h_bar + 2 * omega_bar.
cfg.omega_bar = 3.7e-3;
cfg.delta_nld_bar = norm(inv(cfg.I_star), inf) * cfg.h_bar + 2.0 * cfg.omega_bar;

% Eq. (65) is OCR-corrupted. The paper explicitly reports:
% ||Delta_NL||_inf = ||Delta_nld||_inf + ||Delta_sat||_inf = 0.5816.
cfg.delta_sat_bar = max(cfg.delta_nl_total_bar_paper - cfg.delta_nld_bar, 0.0);

% Local uncertainty channel used to emulate Eq. (66):
% nonlinear effects enter the angular-rate-error dynamics.
cfg.nl_injection_matrix = [zeros(3), zeros(3); eye(3), eye(3)];

cfg.inertia_levels = [20, 30, 40];
cfg.delta_nl_levels = [1.0, 3.0, 4.0];
cfg.torque_levels = [1.0, 0.9, 0.8];
cfg.gamma_levels = [1.0, 1.1, 1.2];

cfg.colors = [
    0.09, 0.38, 0.65;
    0.92, 0.56, 0.14;
    0.72, 0.16, 0.18
];
end


function [linear_rows, nonlinear_rows] = compute_all_rows(cfg)
linear_rows = repmat(empty_row(), 4, 1);
nonlinear_rows = repmat(empty_row(), 4, 1);

linear_rows(1) = compute_row(cfg, "inertia_linear");
nonlinear_rows(1) = compute_row(cfg, "inertia_nonlinear");

linear_rows(2) = compute_row(cfg, "dnld_linear");
nonlinear_rows(2) = compute_row(cfg, "delta_nl_nonlinear");

linear_rows(3) = compute_row(cfg, "tau_linear");
nonlinear_rows(3) = compute_row(cfg, "tau_nonlinear");

linear_rows(4) = compute_row(cfg, "gamma_linear");
nonlinear_rows(4) = compute_row(cfg, "gamma_nonlinear");
end


function candidate_linear_rows = compute_candidate_linear_rows(cfg)
candidate_linear_rows = repmat(empty_row(), 4, 1);
candidate_linear_rows(1) = compute_candidate_row(cfg, "inertia");
candidate_linear_rows(2) = compute_candidate_row(cfg, "dnld");
candidate_linear_rows(3) = compute_candidate_row(cfg, "tau");
candidate_linear_rows(4) = compute_candidate_row(cfg, "gamma");
end


function row = compute_candidate_row(cfg, kind)
switch kind
    case "inertia"
        values = cfg.inertia_levels;
        row = init_row("candidate_inertia_linear", {"20%I^*", "30%I^*", "40%I^*"}, ...
            "Candidate \Delta_I LFT", [0.0, 0.55]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = values(k);
            opts.candidate_gain = 60.0;
            row.curves(k) = compute_candidate_curve(cfg, opts);
        end

    case "dnld"
        values = cfg.delta_nl_levels;
        row = init_row("candidate_dnld_linear", {"\Delta_{nld}", "3\Delta_{nld}", "4\Delta_{nld}"}, ...
            "Candidate dynamic term", [0.0, 0.55]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = 20.0;
            opts.candidate_gain = 60.0 * values(k);
            row.curves(k) = compute_candidate_curve(cfg, opts);
        end

    case "tau"
        values = cfg.torque_levels;
        row = init_row("candidate_tau_linear", {"\tau", "0.9\tau", "0.8\tau"}, ...
            "Candidate available torque", [0.0, 0.55]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = 20.0;
            opts.candidate_gain = 60.0 / max(values(k), 0.1);
            row.curves(k) = compute_candidate_curve(cfg, opts);
        end

    case "gamma"
        values = cfg.gamma_levels;
        row = init_row("candidate_gamma_linear", {"\gamma", "1.1\gamma", "1.2\gamma"}, ...
            "Candidate control gain", [0.0, 0.70]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = 20.0;
            opts.candidate_gain = 60.0 * values(k);
            row.curves(k) = compute_candidate_curve(cfg, opts);
        end

    otherwise
        error("Unknown candidate row kind: %s", kind);
end
end


function mu_curve = compute_candidate_curve(cfg, opts)
A0 = nominal_closed_loop_matrix(cfg, opts.gamma_scale, opts.torque_scale);
d = ureal("dCand", 1.0, "Percentage", opts.inertia_pct);
E = [zeros(3), zeros(3); eye(3), zeros(3)];
A = A0 + opts.candidate_gain * (d - 1.0) * E;
sys = ss(A, eye(6), eye(6), zeros(6));
mu_curve = evaluate_mu_bounds(sys, cfg.frequency_rad_s);
end


function A0 = nominal_closed_loop_matrix(cfg, gamma_scale, torque_scale)
gamma_eff = cfg.gamma * gamma_scale;
Gamma = gamma_eff * eye(3);
K = (torque_scale * Gamma) / cfg.sigma_bar;
A0 = [
    zeros(3), 0.5 * eye(3);
    -K * cfg.Lambda, -K
];
end


function row = empty_row()
row = struct( ...
    "study_id", "", ...
    "legend_labels", {{}}, ...
    "row_label", "", ...
    "y_limits", [0.0, 1.0], ...
    "curves", repmat(empty_curve(), 1, 0));
end


function curve = empty_curve()
curve = struct( ...
    "frequency_rad_s", zeros(0, 1), ...
    "mu_upper", zeros(0, 1), ...
    "mu_lower", zeros(0, 1), ...
    "mu_upper_peak", 0.0, ...
    "mu_lower_peak", 0.0, ...
    "peak_frequency_rad_s", 0.0, ...
    "n_delta", 0.0);
end


function row = compute_row(cfg, study_id)
switch study_id
    case "inertia_linear"
        values = cfg.inertia_levels;
        row = init_row(study_id, {"20%I^*", "30%I^*", "40%I^*"}, ...
            "Inertia uncertainty", [0.02, 0.52]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = values(k);
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "inertia_nonlinear"
        values = cfg.inertia_levels;
        row = init_row(study_id, {"20%I^*", "30%I^*", "40%I^*"}, ...
            "Inertia uncertainty", [0.05, 1.45]);
        for k = 1:numel(values)
            opts = default_options();
            opts.inertia_pct = values(k);
            opts.include_dnld = true;
            opts.include_dsat = true;
            opts.scale_nl_with_inertia = true;
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "dnld_linear"
        values = cfg.delta_nl_levels;
        row = init_row(study_id, {"\Delta_{nld}", "3\Delta_{nld}", "4\Delta_{nld}"}, ...
            "Dynamic nonlinear term only", [0.24, 0.45]);
        for k = 1:numel(values)
            opts = default_options();
            opts.include_dnld = true;
            opts.nl_scale = values(k);
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "delta_nl_nonlinear"
        values = cfg.delta_nl_levels;
        row = init_row(study_id, {"\Delta_{NL}", "3\Delta_{NL}", "4\Delta_{NL}"}, ...
            "Full nonlinear uncertainty", [0.05, 0.78]);
        for k = 1:numel(values)
            opts = default_options();
            opts.include_dnld = true;
            opts.include_dsat = true;
            opts.nl_scale = values(k);
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "tau_linear"
        values = cfg.torque_levels;
        row = init_row(study_id, {"\tau", "0.9\tau", "0.8\tau"}, ...
            "Available torque", [0.02, 0.26]);
        for k = 1:numel(values)
            opts = default_options();
            opts.torque_scale = values(k);
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "tau_nonlinear"
        values = cfg.torque_levels;
        row = init_row(study_id, {"\tau", "0.9\tau", "0.8\tau"}, ...
            "Available torque", [0.05, 0.82]);
        for k = 1:numel(values)
            opts = default_options();
            opts.torque_scale = values(k);
            opts.include_dnld = true;
            opts.include_dsat = true;
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "gamma_linear"
        values = cfg.gamma_levels;
        row = init_row(study_id, {"\gamma", "1.1\gamma", "1.2\gamma"}, ...
            "Control gain", [0.02, 0.28]);
        for k = 1:numel(values)
            opts = default_options();
            opts.gamma_scale = values(k);
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    case "gamma_nonlinear"
        values = cfg.gamma_levels;
        row = init_row(study_id, {"\gamma", "1.1\gamma", "1.2\gamma"}, ...
            "Control gain", [0.05, 1.05]);
        for k = 1:numel(values)
            opts = default_options();
            opts.gamma_scale = values(k);
            opts.include_dnld = true;
            opts.include_dsat = true;
            row.curves(k) = compute_mu_curve(cfg, opts);
        end

    otherwise
        error("Unknown study_id: %s", study_id);
end
end


function row = init_row(study_id, legend_labels, row_label, y_limits)
row = empty_row();
row.study_id = study_id;
row.legend_labels = legend_labels;
row.row_label = row_label;
row.y_limits = y_limits;
end


function opts = default_options()
opts = struct();
opts.inertia_pct = 20.0;
opts.gamma_scale = 1.0;
opts.torque_scale = 1.0;
opts.nl_scale = 1.0;
opts.include_dnld = false;
opts.include_dsat = false;
opts.scale_nl_with_inertia = false;
end


function mu_curve = compute_mu_curve(cfg, opts)
sys = build_uncertain_system(cfg, opts);
mu_curve = evaluate_mu_bounds(sys, cfg.frequency_rad_s);
end


function sys = build_uncertain_system(cfg, opts)
Iunc = build_inertia_uncertainty(cfg.I_star, opts.inertia_pct);

gamma_eff = cfg.gamma * opts.gamma_scale;
Gamma = gamma_eff * eye(3);
K = (opts.torque_scale * inv(Iunc) * cfg.I_star * Gamma) / cfg.sigma_bar;

A = [
    zeros(3), 0.5 * eye(3);
    -K * cfg.Lambda, -K
];

if opts.include_dnld || opts.include_dsat
    nl_scale = opts.nl_scale;
    if opts.scale_nl_with_inertia
        nl_scale = nl_scale * inertia_nonlinear_scale(opts.inertia_pct);
    end

    if opts.include_dnld
        dnld_bar = cfg.delta_nld_bar * nl_scale;
        dnld = ureal("dnld", 0.0, "Range", [-dnld_bar, dnld_bar]);
        A = A + dnld * cfg.nl_injection_matrix;
    end

    if opts.include_dsat
        % A reduced available torque and a larger gamma both make the
        % saturation-related uncertainty more critical.
        sat_scale = nl_scale * opts.gamma_scale / max(opts.torque_scale, 0.1);
        dsat_bar = cfg.delta_sat_bar * sat_scale;
        dsat = ureal("dsat01", 0.5, "Range", [0.0, 1.0]);
        A = A + (dsat_bar * dsat) * cfg.nl_injection_matrix;
    end
end

sys = ss(A, eye(6), eye(6), zeros(6));
end


function Iunc = build_inertia_uncertainty(Istar, pct)
I11 = ureal("I11", Istar(1,1), "Percentage", pct);
I22 = ureal("I22", Istar(2,2), "Percentage", pct);
I33 = ureal("I33", Istar(3,3), "Percentage", pct);
I12 = ureal("I12", Istar(1,2), "Percentage", pct);
I23 = ureal("I23", Istar(2,3), "Percentage", pct);
Iunc = [I11, I12, 0; I12, I22, I23; 0, I23, I33];
end


function scale = inertia_nonlinear_scale(inertia_pct)
% The paper does not publish the exact LFT matrices used for Fig. 12.
% We scale the nonlinear uncertainty with ||I^{-1}|| using a conservative
% rational rule anchored at the 20% case reported in Section 5.3.
scale = 0.8 / max(1.0 - inertia_pct / 100.0, 0.05);
end


function mu_data = evaluate_mu_bounds(sys, frequency_rad_s)
[M, Delta, block_structure] = lftdata(sys);
n_delta = size(Delta, 1);
M11 = M(1:n_delta, 1:n_delta);

bounds = mussv(frd(M11, frequency_rad_s), block_structure);
resp = bounds.ResponseData;

mu_upper = squeeze(resp(1,1,:));
mu_lower = squeeze(resp(1,2,:));

[mu_upper_peak, idx_peak] = max(mu_upper);

mu_data = struct();
mu_data.frequency_rad_s = frequency_rad_s(:);
mu_data.mu_upper = mu_upper(:);
mu_data.mu_lower = mu_lower(:);
mu_data.mu_upper_peak = mu_upper_peak;
mu_data.mu_lower_peak = max(mu_lower);
mu_data.peak_frequency_rad_s = frequency_rad_s(idx_peak);
mu_data.n_delta = n_delta;
end


function plot_combined_figure(cfg, linear_rows, nonlinear_rows, output_path)
fig = figure("Color", "w", "Position", [80, 40, 860, 1420]);
tlo = tiledlayout(fig, 4, 2, "Padding", "compact", "TileSpacing", "compact");

for idx = 1:4
    ax_left = nexttile(tlo, 2*idx - 1);
    draw_row(ax_left, cfg, linear_rows(idx), false);
    if idx == 1
        title(ax_left, "Linearized system", "FontWeight", "normal");
    end

    ax_right = nexttile(tlo, 2*idx);
    draw_row(ax_right, cfg, nonlinear_rows(idx), true);
    if idx == 1
        title(ax_right, "With non-linearities", "FontWeight", "normal");
    end
end

exportgraphics(fig, output_path, "Resolution", 200);
close(fig);
end


function plot_single_column_figure(cfg, rows, column_title, output_path)
fig = figure("Color", "w", "Position", [120, 40, 430, 1420]);
tlo = tiledlayout(fig, 4, 1, "Padding", "compact", "TileSpacing", "compact");

for idx = 1:4
    ax = nexttile(tlo, idx);
    draw_row(ax, cfg, rows(idx), true);
    if idx == 1
        title(ax, column_title, "FontWeight", "normal");
    end
end

exportgraphics(fig, output_path, "Resolution", 200);
close(fig);
end


function draw_row(ax, cfg, row, show_legend)
hold(ax, "on");

for k = 1:numel(row.curves)
    base_color = cfg.colors(k, :);
    lower_color = lighten(base_color, 0.58);
    semilogx(ax, row.curves(k).frequency_rad_s, row.curves(k).mu_upper, ...
        "Color", base_color, "LineWidth", 1.6);
    semilogx(ax, row.curves(k).frequency_rad_s, row.curves(k).mu_lower, ...
        "Color", lower_color, "LineWidth", 1.1);
end

grid(ax, "on");
ax.XScale = "log";
ax.XLim = cfg.frequency_limits;
ax.YLim = row.y_limits;
ax.Box = "on";
ax.GridAlpha = 0.25;
ax.MinorGridAlpha = 0.18;
ax.FontName = "Times New Roman";
ax.FontSize = 10;

xlabel(ax, "Frequency (rad/s)");
ylabel(ax, "Magnitude (abs)");
text(ax, 0.04, 0.90, row.row_label, ...
    "Units", "normalized", "FontSize", 9, ...
    "FontName", "Times New Roman");

if show_legend
    legend_handles = gobjects(numel(row.legend_labels), 1);
    for k = 1:numel(row.legend_labels)
        legend_handles(k) = plot(ax, nan, nan, ...
            "Color", cfg.colors(k, :), "LineWidth", 1.6);
    end
    legend(ax, legend_handles, row.legend_labels, ...
        "Location", "northeast", "FontSize", 8, "Box", "on");
end
end


function out = lighten(color, factor)
out = color + (1.0 - color) * factor;
end


function summary = build_summary(cfg, linear_rows, nonlinear_rows)
summary = struct();
summary.frequency_limits = cfg.frequency_limits;
summary.delta_nld_bar_eq64 = cfg.delta_nld_bar;
summary.delta_sat_bar_from_paper_total = cfg.delta_sat_bar;
summary.delta_nl_total_bar_paper = cfg.delta_nl_total_bar_paper;
summary.nonlinear_injection = "[0 0; I3 I3]";
summary.note = [ ...
    "Eq. (65) is OCR-corrupted in the local cache. The reconstruction uses " ...
    "the paper-reported total ||Delta_NL||_inf = 0.5816, split into " ...
    "Delta_nld + Delta_sat, and injects the local uncertainty into the " ...
    "angular-rate-error dynamics as suggested by Eq. (66)." ...
];

summary.linear = row_peaks(linear_rows);
summary.nonlinear = row_peaks(nonlinear_rows);
end


function out = row_peaks(rows)
out = struct();
for idx = 1:numel(rows)
    peaks = zeros(1, numel(rows(idx).curves));
    peak_freqs = zeros(1, numel(rows(idx).curves));
    for k = 1:numel(rows(idx).curves)
        peaks(k) = rows(idx).curves(k).mu_upper_peak;
        peak_freqs(k) = rows(idx).curves(k).peak_frequency_rad_s;
    end
    out.(matlab.lang.makeValidName(rows(idx).study_id)) = struct( ...
        "legend_labels", {rows(idx).legend_labels}, ...
        "upper_peaks", peaks, ...
        "peak_frequency_rad_s", peak_freqs);
end
end


function write_summary_json(summary, output_path)
json_text = jsonencode(summary, "PrettyPrint", true);
fid = fopen(output_path, "w");
if fid < 0
    error("Cannot open %s for writing.", output_path);
end
cleaner = onCleanup(@() fclose(fid));
fwrite(fid, json_text, "char");
end
