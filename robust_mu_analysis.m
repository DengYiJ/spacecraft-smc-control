function robust_mu_analysis()
%ROBUST_MU_ANALYSIS Robust stability analysis from Section 4.3.
%
% This script reconstructs the local mu-analysis workflow discussed in
% Section 4.3 and Section 5.3 of the paper:
% - Step 1: linearized closed-loop system with inertia uncertainty only.
% - Step 2: nonlinear extension with additional Delta_NL uncertainty.
%
% Notes on the nonlinear extension:
% - Eq. (64) can be read consistently from the local paper cache.
% - Eq. (65) is OCR-corrupted in the available text extraction.
% - The paper explicitly reports ||Delta_NL||_inf = 0.5816 in Section 5.3.
%   To avoid silently guessing, this script reports both:
%   (i) an OCR-based direct-additive reconstruction, and
%   (ii) a direct-additive model using the paper-reported total 0.5816.
%
% Usage:
%   matlab -batch "robust_mu_analysis"

cfg = make_config();
result_dir = fullfile(pwd, 'result');
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

fprintf('Running mu-analysis with MATLAB mussv...\n');

lin_sys = build_uncertain_closed_loop(cfg, cfg.inertia_uncertainty_pct, 0.0);
lin_mu = compute_mu_bounds(lin_sys, cfg.frequency_rad_s);

ocr_delta = estimate_delta_nl_from_eq64_eq65_ocr(cfg);
nl_ocr_sys = build_uncertain_closed_loop( ...
    cfg, cfg.inertia_uncertainty_pct, ocr_delta.total_bar_direct_additive);
nl_ocr_mu = compute_mu_bounds(nl_ocr_sys, cfg.frequency_rad_s);

nl_paper_sys = build_uncertain_closed_loop( ...
    cfg, cfg.inertia_uncertainty_pct, cfg.delta_nl_total_bar_paper);
nl_paper_mu = compute_mu_bounds(nl_paper_sys, cfg.frequency_rad_s);

summary = build_summary(cfg, lin_mu, ocr_delta, nl_ocr_mu, nl_paper_mu);

plot_mu_bounds(cfg, lin_mu, nl_ocr_mu, nl_paper_mu, result_dir);
write_summary(summary, result_dir);

fprintf('Saved robust mu-analysis outputs:\n');
fprintf('  %s\n', fullfile(result_dir, 'fig12_like_mu_analysis.png'));
fprintf('  %s\n', fullfile(result_dir, 'mu_analysis_summary.json'));
fprintf('  %s\n', fullfile(result_dir, 'mu_analysis_results.mat'));
fprintf('Linearized peak upper mu: %.4f at %.4g rad/s\n', ...
    summary.linearized.mu_upper_peak, summary.linearized.peak_frequency_rad_s);
fprintf('Nonlinear OCR peak upper mu: %.4f at %.4g rad/s\n', ...
    summary.nonlinear_ocr.mu_upper_peak, summary.nonlinear_ocr.peak_frequency_rad_s);
fprintf('Nonlinear paper-total peak upper mu: %.4f at %.4g rad/s\n', ...
    summary.nonlinear_paper.mu_upper_peak, summary.nonlinear_paper.peak_frequency_rad_s);
end


function cfg = make_config()
cfg = struct();

% Paper parameters from Section 5.1.
cfg.I_star = [30 -3 0; -3 30 -2; 0 -2 40];
cfg.gamma = 2.0e-4;
cfg.lambda = 0.01;
cfg.sigma_bar = 5.0e-4;
cfg.omega_bar = 3.7e-3;
cfg.tau_bar = 8.2e-3;
cfg.h_bar = 0.1968;
cfg.d_bar = 8.7e-5;
cfg.inertia_uncertainty_pct = 20.0;

cfg.Gamma = cfg.gamma * eye(3);
cfg.Lambda = cfg.lambda * eye(3);
cfg.frequency_rad_s = logspace(-3, 2, 120);

% Section 5.3 explicitly reports this total nonlinear bound.
cfg.delta_nl_total_bar_paper = 0.5816;
end


function sys = build_uncertain_closed_loop(cfg, inertia_pct, delta_nl_bar)
% Eq. (61)-(62): local linearized closed-loop model around q=[1,0], omega=0.

J11 = ureal('J11', cfg.I_star(1,1), 'Percentage', inertia_pct);
J22 = ureal('J22', cfg.I_star(2,2), 'Percentage', inertia_pct);
J33 = ureal('J33', cfg.I_star(3,3), 'Percentage', inertia_pct);
J12 = ureal('J12', cfg.I_star(1,2), 'Percentage', inertia_pct);
J23 = ureal('J23', cfg.I_star(2,3), 'Percentage', inertia_pct);

J_unc = [J11 J12 0; J12 J22 J23; 0 J23 J33];

% x = [e_eps; e_omega], with Eq. (61) and Eq. (62).
K = (inv(J_unc) * cfg.I_star * cfg.Gamma) / cfg.sigma_bar;
A = [
    zeros(3), 0.5 * eye(3);
    -K * cfg.Lambda, -K
];

if delta_nl_bar > 0.0
    % Direct additive reading of Eq. (66):
    % e_dot = A e + Delta_NL e
    delta_nl = ureal('delta_nl', 0.0, 'Range', [-delta_nl_bar, delta_nl_bar]);
    A = A + delta_nl * eye(6);
end

% Identity input/output channels make lftdata expose the uncertainty
% feedback block M11 needed by mussv, without altering its value.
sys = ss(A, eye(6), eye(6), zeros(6));
end


function mu_data = compute_mu_bounds(sys, frequency_rad_s)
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
mu_data.robustly_stable_upper_bound = mu_upper_peak < 1.0;
mu_data.n_delta = n_delta;
end


function ocr_delta = estimate_delta_nl_from_eq64_eq65_ocr(cfg)
% Eq. (64) is legible in the local cache:
% ||Delta_nld||_inf = ||I*^{-1}||_inf * h_bar + 2 * omega_bar
%
% Eq. (65) is OCR-corrupted. We use the most plausible direct reading:
% Delta_sat_bar ~= ||I*^{-1}||_inf * (gamma/sigma_bar - tau_bar + d_bar/(2*omega_bar))
%
% This estimate is kept only as a diagnostic reference because it does not
% reproduce the paper's reported ||Delta_NL||_inf = 0.5816.

J_inv_inf = norm(inv(cfg.I_star), inf);
delta_nld_bar = J_inv_inf * cfg.h_bar + 2.0 * cfg.omega_bar;
delta_sat_bar_assumed = J_inv_inf * ( ...
    cfg.gamma / cfg.sigma_bar - cfg.tau_bar + cfg.d_bar / (2.0 * cfg.omega_bar));

ocr_delta = struct();
ocr_delta.J_inv_inf = J_inv_inf;
ocr_delta.delta_nld_bar = delta_nld_bar;
ocr_delta.delta_sat_bar_assumed = delta_sat_bar_assumed;
ocr_delta.total_bar_direct_additive = delta_nld_bar + delta_sat_bar_assumed;
end


function summary = build_summary(cfg, lin_mu, ocr_delta, nl_ocr_mu, nl_paper_mu)
summary = struct();

summary.linearized = struct( ...
    'inertia_uncertainty_pct', cfg.inertia_uncertainty_pct, ...
    'mu_upper_peak', lin_mu.mu_upper_peak, ...
    'mu_lower_peak', lin_mu.mu_lower_peak, ...
    'peak_frequency_rad_s', lin_mu.peak_frequency_rad_s, ...
    'robustly_stable_upper_bound', lin_mu.robustly_stable_upper_bound, ...
    'n_delta', lin_mu.n_delta);

summary.ocr_based_delta_nl = struct( ...
    'J_inv_inf', ocr_delta.J_inv_inf, ...
    'delta_nld_bar_eq64', ocr_delta.delta_nld_bar, ...
    'delta_sat_bar_eq65_assumed', ocr_delta.delta_sat_bar_assumed, ...
    'delta_nl_total_bar_direct_additive', ocr_delta.total_bar_direct_additive, ...
    'paper_reported_delta_nl_total_bar', cfg.delta_nl_total_bar_paper);

summary.nonlinear_ocr = struct( ...
    'mu_upper_peak', nl_ocr_mu.mu_upper_peak, ...
    'mu_lower_peak', nl_ocr_mu.mu_lower_peak, ...
    'peak_frequency_rad_s', nl_ocr_mu.peak_frequency_rad_s, ...
    'robustly_stable_upper_bound', nl_ocr_mu.robustly_stable_upper_bound, ...
    'n_delta', nl_ocr_mu.n_delta);

summary.nonlinear_paper = struct( ...
    'mu_upper_peak', nl_paper_mu.mu_upper_peak, ...
    'mu_lower_peak', nl_paper_mu.mu_lower_peak, ...
    'peak_frequency_rad_s', nl_paper_mu.peak_frequency_rad_s, ...
    'robustly_stable_upper_bound', nl_paper_mu.robustly_stable_upper_bound, ...
    'n_delta', nl_paper_mu.n_delta);

summary.notes = { ...
    'Linearized mu-analysis is implemented directly from Eq. (61)-(62) using MATLAB mussv.', ...
    'Eq. (65) is OCR-corrupted in the available local extraction and was only used to build a diagnostic OCR-based estimate.', ...
    'The paper explicitly reports ||Delta_NL||_inf = 0.5816; this script includes that value as a separate direct-additive test case.', ...
    'If the direct-additive Eq. (66) interpretation of Delta_NL does not match the paper figure, the nonlinear LFT interconnection likely needs a more careful reconstruction than a scalar shift on A.' ...
};
end


function plot_mu_bounds(cfg, lin_mu, nl_ocr_mu, nl_paper_mu, result_dir)
fig = figure('Color', 'w', 'Position', [100 100 1600 480]);
tiledlayout(fig, 1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
semilogx(lin_mu.frequency_rad_s, lin_mu.mu_upper, 'LineWidth', 1.6, 'Color', [0.07 0.38 0.65]);
hold on;
semilogx(lin_mu.frequency_rad_s, lin_mu.mu_lower, '--', 'LineWidth', 1.2, 'Color', [0.07 0.38 0.65]);
yline(1.0, ':k', 'LineWidth', 1.0);
grid on;
xlabel('\omega [rad/s]');
ylabel('\mu bounds');
title({'Linearized System', '\Delta_I = \pm 20% I^*'});
legend('Upper bound', 'Lower bound', '\mu = 1', 'Location', 'best');

nexttile;
semilogx(nl_ocr_mu.frequency_rad_s, nl_ocr_mu.mu_upper, 'LineWidth', 1.6, 'Color', [0.80 0.33 0.00]);
hold on;
semilogx(nl_ocr_mu.frequency_rad_s, nl_ocr_mu.mu_lower, '--', 'LineWidth', 1.2, 'Color', [0.80 0.33 0.00]);
yline(1.0, ':k', 'LineWidth', 1.0);
grid on;
xlabel('\omega [rad/s]');
ylabel('\mu bounds');
title({'Nonlinear Extension', 'Direct Eq. (64)+(65) OCR Reading'});
legend('Upper bound', 'Lower bound', '\mu = 1', 'Location', 'best');

nexttile;
semilogx(nl_paper_mu.frequency_rad_s, nl_paper_mu.mu_upper, 'LineWidth', 1.6, 'Color', [0.55 0.10 0.60]);
hold on;
semilogx(nl_paper_mu.frequency_rad_s, nl_paper_mu.mu_lower, '--', 'LineWidth', 1.2, 'Color', [0.55 0.10 0.60]);
yline(1.0, ':k', 'LineWidth', 1.0);
grid on;
xlabel('\omega [rad/s]');
ylabel('\mu bounds');
title({'Nonlinear Extension', 'Direct Eq. (66) with ||\Delta_{NL}||_\infty = 0.5816'});
legend('Upper bound', 'Lower bound', '\mu = 1', 'Location', 'best');

sgtitle(fig, 'Fig. 12-like \mu-analysis from Section 4.3 / 5.3');
exportgraphics(fig, fullfile(result_dir, 'fig12_like_mu_analysis.png'), 'Resolution', 180);
save(fullfile(result_dir, 'mu_analysis_results.mat'), ...
    'cfg', 'lin_mu', 'nl_ocr_mu', 'nl_paper_mu');
close(fig);
end


function write_summary(summary, result_dir)
json_text = jsonencode(summary, 'PrettyPrint', true);
fid = fopen(fullfile(result_dir, 'mu_analysis_summary.json'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', json_text);
end
