function robust_mu_analysis_lowfreq()
%ROBUST_MU_ANALYSIS_LOWFREQ Compatibility wrapper.
%
% The paper-like reconstruction is now centralized in ROBUST_MU_ANALYSIS.
% This wrapper is kept so existing commands still regenerate:
% - result/fig12_like_mu_analysis.png
% - result/fig12_lowfreq_linearized.png
% - result/fig12_lowfreq_nonlinear.png

robust_mu_analysis();
end
