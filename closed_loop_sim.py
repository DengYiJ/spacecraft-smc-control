from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from apf_guidance import APFGuidance
from paper_args import build_paper_env
from rw_cluster import ReactionWheelCluster
from smc_controller import SMCController
from spacecraft_env import SpacecraftEnv


@dataclass(frozen=True)
class ClosedLoopHistory:
    time: np.ndarray
    spacecraft_state: np.ndarray
    actuator_state: np.ndarray
    q_ref: np.ndarray
    omega_ref_body: np.ndarray
    tau_cmd_body: np.ndarray
    tau_body_actual: np.ndarray
    tau_w_cmd: np.ndarray
    tau_w_sat: np.ndarray
    tau_w_actual: np.ndarray
    h_w: np.ndarray
    h_body: np.ndarray
    q_error_guidance: np.ndarray
    boresight_inertial: np.ndarray
    obstacle_angles_deg: np.ndarray
    obstacle_tilde_eps_norm: np.ndarray
    obstacle_tilde_eta: np.ndarray
    obstacle_repulsive_inertial: np.ndarray
    omega_attractive_inertial: np.ndarray
    omega_repulsive_inertial: np.ndarray
    omega_field_inertial: np.ndarray
    q_error_smc: np.ndarray
    omega_error: np.ndarray
    sigma: np.ndarray
    sat_sigma: np.ndarray
    u_normalized: np.ndarray
    constraint_margin_deg: np.ndarray


class ClosedLoopSimulator:
    """Multi-rate simulator for Fig. 7: APF 1 Hz, SMC 20 Hz, continuous plant."""

    def __init__(
        self,
        env: SpacecraftEnv,
        guidance: APFGuidance,
        controller: SMCController,
        rw_cluster: ReactionWheelCluster,
        apf_period_s: float = 1.0,
        control_period_s: float = 0.05,
    ) -> None:
        self.env = env
        self.guidance = guidance
        self.controller = controller
        self.rw_cluster = rw_cluster
        self.apf_period_s = float(apf_period_s)
        self.control_period_s = float(control_period_s)

    @classmethod
    def from_arg(cls, arg: SimpleNamespace) -> "ClosedLoopSimulator":
        env = build_paper_env(arg, include_disturbance=True, body_torque_input=True)
        guidance = APFGuidance.from_arg(arg)
        controller = SMCController.from_arg(arg)
        rw_cluster = ReactionWheelCluster.from_arg(arg)
        return cls(
            env=env,
            guidance=guidance,
            controller=controller,
            rw_cluster=rw_cluster,
            apf_period_s=arg.apf.guidance_period_s,
            control_period_s=arg.controller.smc_period_s,
        )

    def _combined_derivatives(
        self, t: float, state: np.ndarray, tau_cmd_body: np.ndarray
    ) -> np.ndarray:
        x_sc = state[:10]
        x_rw = state[10:]
        rw_out = self.rw_cluster.output(x_rw, tau_cmd_body)
        x_sc_eff = x_sc.copy()
        x_sc_eff[7:10] = rw_out.h_body
        x_sc_dot = self.env.derivatives(t, x_sc_eff, rw_out.tau_body_actual)
        x_sc_dot[7:10] = -rw_out.tau_body_actual
        x_rw_dot = self.rw_cluster.derivatives(x_rw, tau_cmd_body)
        return np.concatenate((x_sc_dot, x_rw_dot))

    def _rk4_step(
        self, t: float, state: np.ndarray, dt: float, tau_cmd_body: np.ndarray
    ) -> np.ndarray:
        f = self._combined_derivatives
        k1 = f(t, state, tau_cmd_body)
        k2 = f(t + 0.5 * dt, state + 0.5 * dt * k1, tau_cmd_body)
        k3 = f(t + 0.5 * dt, state + 0.5 * dt * k2, tau_cmd_body)
        k4 = f(t + dt, state + dt * k3, tau_cmd_body)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def run(
        self,
        t_final: float,
        x_sc0: np.ndarray,
        x_rw0: np.ndarray | None = None,
        max_internal_step: float = 0.01,
        integrator: str = "rk4",
    ) -> ClosedLoopHistory:
        x_sc = np.asarray(x_sc0, dtype=float).reshape(10)
        x_rw = (
            self.rw_cluster.initial_state()
            if x_rw0 is None
            else np.asarray(x_rw0, dtype=float).reshape(self.rw_cluster.state_size)
        )

        self.guidance.reset()
        self.guidance.update(0.0, x_sc)
        q_ref0, omega_ref0 = self.guidance.reference_at(0.0)
        guide_out0 = self.guidance.last_result
        smc_out0 = self.controller.compute(x_sc, q_ref0, omega_ref0)
        rw_out0 = self.rw_cluster.output(x_rw, smc_out0.tau_cmd_body)
        x_sc[7:10] = rw_out0.h_body

        time_hist = [0.0]
        x_sc_hist = [x_sc.copy()]
        x_rw_hist = [x_rw.copy()]
        q_ref_hist = [q_ref0.copy()]
        omega_ref_hist = [omega_ref0.copy()]
        tau_cmd_hist = [smc_out0.tau_cmd_body.copy()]
        tau_act_hist = [rw_out0.tau_body_actual.copy()]
        tau_w_cmd_hist = [rw_out0.tau_w_cmd.copy()]
        tau_w_sat_hist = [rw_out0.tau_w_sat.copy()]
        tau_w_act_hist = [rw_out0.tau_w_actual.copy()]
        h_w_hist = [rw_out0.h_w.copy()]
        h_body_hist = [rw_out0.h_body.copy()]
        q_err_guidance_hist = [guide_out0.q_error.copy()]
        boresight_hist = [guide_out0.boresight_inertial.copy()]
        n_obs = self.guidance.forbidden_directions.shape[0]
        obstacle_angles_hist = [self._pad_obstacle_array(guide_out0.obstacle_angles_deg, n_obs)]
        obstacle_eps_hist = [self._pad_obstacle_array(guide_out0.obstacle_tilde_eps_norm, n_obs)]
        obstacle_eta_hist = [self._pad_obstacle_array(guide_out0.obstacle_tilde_eta, n_obs)]
        obstacle_repulsive_hist = [self._pad_obstacle_matrix(guide_out0.obstacle_repulsive_inertial, n_obs)]
        omega_a_hist = [guide_out0.omega_attractive_inertial.copy()]
        omega_r_hist = [guide_out0.omega_repulsive_inertial.copy()]
        omega_field_hist = [guide_out0.omega_field_inertial.copy()]
        q_err_smc_hist = [smc_out0.q_error.copy()]
        omega_err_hist = [smc_out0.omega_error.copy()]
        sigma_hist = [smc_out0.sigma.copy()]
        sat_sigma_hist = [smc_out0.sat_sigma.copy()]
        u_norm_hist = [smc_out0.u_normalized.copy()]
        margin_hist = [self._constraint_margin_deg(x_sc)]

        t = 0.0
        next_guidance_time = self.apf_period_s
        tau_cmd_body = smc_out0.tau_cmd_body.copy()

        while t < t_final - 1.0e-12:
            if t >= next_guidance_time - 1.0e-12:
                self.guidance.update(t, x_sc)
                next_guidance_time += self.apf_period_s

            q_ref, omega_ref_body = self.guidance.reference_at(t)
            guide_out = self.guidance.last_result
            smc_out = self.controller.compute(x_sc, q_ref, omega_ref_body)
            tau_cmd_body = smc_out.tau_cmd_body

            dt = min(self.control_period_s, t_final - t)
            state0 = np.concatenate((x_sc, x_rw))
            if integrator == "rk4":
                n_substeps = max(1, int(np.ceil(dt / max_internal_step)))
                dt_sub = dt / n_substeps
                state = state0
                tau_local = t
                for _ in range(n_substeps):
                    state = self._rk4_step(tau_local, state, dt_sub, tau_cmd_body)
                    state[:4] = SpacecraftEnv.normalize_quaternion(state[:4])
                    tau_local += dt_sub
                x_sc = state[:10]
                x_rw = state[10:]
            elif integrator == "solve_ivp":
                sol = solve_ivp(
                    fun=lambda tau, x: self._combined_derivatives(tau, x, tau_cmd_body),
                    t_span=(t, t + dt),
                    y0=state0,
                    rtol=1.0e-7,
                    atol=1.0e-9,
                    max_step=max_internal_step,
                )
                x_sc = sol.y[:10, -1]
                x_rw = sol.y[10:, -1]
            else:
                raise ValueError("integrator must be 'rk4' or 'solve_ivp'")

            x_sc[:4] = SpacecraftEnv.normalize_quaternion(x_sc[:4])
            x_rw[2::3] = np.clip(
                x_rw[2::3],
                -self.rw_cluster.h_w_limit,
                self.rw_cluster.h_w_limit,
            )
            rw_out = self.rw_cluster.output(x_rw, tau_cmd_body)
            x_sc[7:10] = rw_out.h_body

            t = t + dt
            time_hist.append(t)
            x_sc_hist.append(x_sc.copy())
            x_rw_hist.append(x_rw.copy())
            q_ref_hist.append(q_ref.copy())
            omega_ref_hist.append(omega_ref_body.copy())
            tau_cmd_hist.append(tau_cmd_body.copy())
            tau_act_hist.append(rw_out.tau_body_actual.copy())
            tau_w_cmd_hist.append(rw_out.tau_w_cmd.copy())
            tau_w_sat_hist.append(rw_out.tau_w_sat.copy())
            tau_w_act_hist.append(rw_out.tau_w_actual.copy())
            h_w_hist.append(rw_out.h_w.copy())
            h_body_hist.append(rw_out.h_body.copy())
            q_err_guidance_hist.append(guide_out.q_error.copy())
            boresight_hist.append(guide_out.boresight_inertial.copy())
            obstacle_angles_hist.append(
                self._pad_obstacle_array(guide_out.obstacle_angles_deg, n_obs)
            )
            obstacle_eps_hist.append(
                self._pad_obstacle_array(guide_out.obstacle_tilde_eps_norm, n_obs)
            )
            obstacle_eta_hist.append(
                self._pad_obstacle_array(guide_out.obstacle_tilde_eta, n_obs)
            )
            obstacle_repulsive_hist.append(
                self._pad_obstacle_matrix(guide_out.obstacle_repulsive_inertial, n_obs)
            )
            omega_a_hist.append(guide_out.omega_attractive_inertial.copy())
            omega_r_hist.append(guide_out.omega_repulsive_inertial.copy())
            omega_field_hist.append(guide_out.omega_field_inertial.copy())
            q_err_smc_hist.append(smc_out.q_error.copy())
            omega_err_hist.append(smc_out.omega_error.copy())
            sigma_hist.append(smc_out.sigma.copy())
            sat_sigma_hist.append(smc_out.sat_sigma.copy())
            u_norm_hist.append(smc_out.u_normalized.copy())
            margin_hist.append(self._constraint_margin_deg(x_sc))

        return ClosedLoopHistory(
            time=np.asarray(time_hist),
            spacecraft_state=np.asarray(x_sc_hist),
            actuator_state=np.asarray(x_rw_hist),
            q_ref=np.asarray(q_ref_hist),
            omega_ref_body=np.asarray(omega_ref_hist),
            tau_cmd_body=np.asarray(tau_cmd_hist),
            tau_body_actual=np.asarray(tau_act_hist),
            tau_w_cmd=np.asarray(tau_w_cmd_hist),
            tau_w_sat=np.asarray(tau_w_sat_hist),
            tau_w_actual=np.asarray(tau_w_act_hist),
            h_w=np.asarray(h_w_hist),
            h_body=np.asarray(h_body_hist),
            q_error_guidance=np.asarray(q_err_guidance_hist),
            boresight_inertial=np.asarray(boresight_hist),
            obstacle_angles_deg=np.asarray(obstacle_angles_hist),
            obstacle_tilde_eps_norm=np.asarray(obstacle_eps_hist),
            obstacle_tilde_eta=np.asarray(obstacle_eta_hist),
            obstacle_repulsive_inertial=np.asarray(obstacle_repulsive_hist),
            omega_attractive_inertial=np.asarray(omega_a_hist),
            omega_repulsive_inertial=np.asarray(omega_r_hist),
            omega_field_inertial=np.asarray(omega_field_hist),
            q_error_smc=np.asarray(q_err_smc_hist),
            omega_error=np.asarray(omega_err_hist),
            sigma=np.asarray(sigma_hist),
            sat_sigma=np.asarray(sat_sigma_hist),
            u_normalized=np.asarray(u_norm_hist),
            constraint_margin_deg=np.asarray(margin_hist),
        )

    def _constraint_margin_deg(self, x_sc: np.ndarray) -> float:
        report = self.env.check_constraints(x_sc)
        if not report["reports"]:
            return np.inf
        min_angle = min(item.angle_deg for item in report["reports"])
        return float(min_angle - self.guidance.theta_min_deg)

    @staticmethod
    def _pad_obstacle_array(values: np.ndarray, n_obs: int) -> np.ndarray:
        arr = np.full(n_obs, np.nan, dtype=float)
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size:
            arr[: min(n_obs, values.size)] = values[:n_obs]
        return arr

    @staticmethod
    def _pad_obstacle_matrix(values: np.ndarray, n_obs: int) -> np.ndarray:
        arr = np.full((n_obs, 3), np.nan, dtype=float)
        values = np.asarray(values, dtype=float)
        if values.size:
            rows = min(n_obs, values.shape[0])
            arr[:rows, :] = values[:rows, :]
        return arr
