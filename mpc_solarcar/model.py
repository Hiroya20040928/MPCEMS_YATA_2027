import math
import numpy as np
try:
    import casadi as ca
except ImportError:  # Numeric ROS/offline paths do not require CasADi.
    ca = None
from dataclasses import dataclass
from .utils_maps import read_eff_map, read_Rint_map, read_map, bilinear_interp, read_1d_map

def _is_symbolic(x):
    return ca is not None and (
        isinstance(x, (ca.SX, ca.MX))
        or (hasattr(x, 'is_symbolic') and x.is_symbolic())
    )

@dataclass
class Params:
    dt: float=600.0
    rho: float=1.18
    air_density_mode: str='constant'
    air_density_reference_pressure_pa: float=101325.0
    CdA: float=0.13
    Crr: float=0.002
    Crr_per_wheel: float=0.0
    m: float=250.0
    g: float=9.80665
    P_aux: float=60.0
    P_aux_stopped: float=60.0
    P_aux_night: float=0.0
    aux_night_ghi_threshold_wm2: float=20.0
    gear_eta: float=0.98
    gear_ratio: float=6.0
    wheel_radius: float=0.28
    wheel_count: int=4
    driven_wheel_count: int=2
    motor_count: int=1
    motor_type: str='generic'
    inverter_eta: float=1.0
    pv_area: float=4.0
    pv_eta_ref: float=0.23
    pv_mu_p: float=-0.0045
    mppt_eta: float=0.95
    panel_gain: float=1.0
    # Calibration from the vehicle telemetry solar-power channel to actual
    # battery-side solar power. It is applied only at telemetry ingestion.
    solar_measurement_gain_to_pack: float=1.0
    # Aggregate battery-side limit of the installed MPPT channels. A value
    # at or below zero disables clipping for vehicles without declared data.
    pv_power_limit_w: float=0.0
    E_nom_Wh: float=3055.0
    Q_nom_Ah: float=0.0
    V_min: float=260.0
    V_max: float=400.0
    I_max: float=120.0
    I_chg_min: float=-90.0
    T_max: float=55.0
    T_min: float=-5.0
    soc_min: float=0.05
    soc_max: float=0.98
    grade_scale: float=1.0
    drive_eff_scale: float=1.0
    regen_eff_scale: float=1.0
    # Conversion efficiency and commanded/available regeneration are distinct.
    # Values below one represent coasting or friction braking that bypasses the
    # electrical regeneration path.
    regen_utilization: float=1.0
    rint_scale: float=1.0
    # These are resistance-value safety limits, not SoC lookup limits.  A
    # non-positive maximum disables the upper clip until pulse-test evidence
    # supplies a defensible bound.
    rint_physical_min_ohm: float=0.0
    rint_physical_max_ohm: float=0.0
    # True when the R0 map is a two-terminal pack pulse result and therefore
    # already contains tabs, bus bars, contactors, fuses, and wiring.
    rint_includes_series_path: bool=False
    r_line_ohm: float=0.01
    r_polarization_ohm: float=0.0
    polarization_tau_sec: float=60.0
    eta_charge: float=1.0

class SolarCarModel:
    def __init__(self, drive_map_path, regen_map_path, Rint_map_path,
                 params=None, panel_eff_map_path=None, mppt_eff_map_path=None,
                 drive_map_eco_path=None, drive_map_power_path=None,
                 regen_map_eco_path=None, regen_map_power_path=None,
                 ocv_soc_map_path=None, r1_map_path=None, tau_map_path=None):
        self.p = params or Params()
        self.aux_power_override_w = None
        self.v_grid, self.tau_grid, self.Z_drv = read_eff_map(drive_map_path)
        self.v_gridR, self.tau_gridR, self.Z_reg = read_eff_map(regen_map_path)
        self.drive_mode = 'auto'
        self.drive_mode_default = 'eco'
        self.drive_mode_tau_margin = 0.0
        self.maps_drive = {
            'default': (self.v_grid, self.tau_grid, self.Z_drv),
        }
        self.maps_regen = {
            'default': (self.v_gridR, self.tau_gridR, self.Z_reg),
        }
        if drive_map_eco_path:
            self.maps_drive['eco'] = read_eff_map(drive_map_eco_path)
        if drive_map_power_path:
            self.maps_drive['power'] = read_eff_map(drive_map_power_path)
        if regen_map_eco_path:
            self.maps_regen['eco'] = read_eff_map(regen_map_eco_path)
        if regen_map_power_path:
            self.maps_regen['power'] = read_eff_map(regen_map_power_path)
        self._update_mode_limits()
        self.Tg, self.zg, self.Rmap = read_Rint_map(Rint_map_path)
        self._rint_symbolic_reference_ohm = float(
            bilinear_interp(self.Tg, self.zg, self.Rmap, 25.0, 0.50)
        )
        self.r1_map = None
        self.tau_map = None
        if r1_map_path:
            self.R1Tg, self.R1zg, self.R1map = read_Rint_map(r1_map_path)
            self._r1_symbolic_reference_ohm = float(
                bilinear_interp(self.R1Tg, self.R1zg, self.R1map, 25.0, 0.50)
            )
            self.r1_map = True
        if tau_map_path:
            self.tauTg, self.tauzg, self.tau_map_values = read_Rint_map(tau_map_path)
            self._tau_symbolic_reference_sec = float(
                bilinear_interp(self.tauTg, self.tauzg, self.tau_map_values, 25.0, 0.50)
            )
            self.tau_map = True
        self.panel_eff_map = None
        self.mppt_eff_map = None
        if panel_eff_map_path:
            try:
                self.Gg, self.Tcg, self.Z_panel = read_map(panel_eff_map_path)
                self.panel_eff_map = True
            except Exception:
                self.panel_eff_map = None
        if mppt_eff_map_path:
            try:
                self.Gm, self.Tm, self.Z_mppt = read_map(mppt_eff_map_path)
                self.mppt_eff_map = True
            except Exception:
                self.mppt_eff_map = None
        self.ocv_soc_map = None
        if ocv_soc_map_path:
            try:
                self.soc_grid, self.ocv_grid = read_1d_map(ocv_soc_map_path)
                self.ocv_soc_map = True
            except Exception:
                self.ocv_soc_map = None

    def eff_drive(self, v_ms, tau_nm):
        if _is_symbolic(v_ms) or _is_symbolic(tau_nm):
            v = ca.fabs(v_ms); t = ca.fabs(tau_nm)
            vN = v/35.0; tN = t/60.0
            eff = 0.92 - 0.08*vN*vN - 0.06*ca.sqrt(tN+1e-9)
            eff = eff * float(self.p.drive_eff_scale)
            return ca.fmin(0.99, ca.fmax(0.55, eff))
        mode = self._select_mode(float(v_ms), float(abs(tau_nm)))
        v_grid, t_grid, Z = self.maps_drive.get(mode, self.maps_drive['default'])
        eff = float(bilinear_interp(v_grid, t_grid, Z, float(v_ms), float(abs(tau_nm))))
        eff *= float(self.p.drive_eff_scale)
        return float(np.clip(eff, 0.55, 0.99))

    def eff_regen(self, v_ms, tau_nm):
        if _is_symbolic(v_ms) or _is_symbolic(tau_nm):
            v = ca.fabs(v_ms); t = ca.fabs(tau_nm)
            vN = v/35.0; tN = t/60.0
            eff = 0.70 + 0.12*vN - 0.05*(tN-0.3)*(tN-0.3)
            eff = eff * float(self.p.regen_eff_scale or self.p.drive_eff_scale)
            return ca.fmin(0.95, ca.fmax(0.40, eff))
        mode = self._select_mode(float(v_ms), float(abs(tau_nm)))
        v_grid, t_grid, Z = self.maps_regen.get(mode, self.maps_regen['default'])
        eff = float(bilinear_interp(v_grid, t_grid, Z, float(v_ms), float(abs(tau_nm))))
        eff *= float(self.p.regen_eff_scale or self.p.drive_eff_scale)
        return float(np.clip(eff, 0.40, 0.95))

    def _update_mode_limits(self):
        self.tau_max = {}
        for k, (_, t_grid, _) in self.maps_drive.items():
            try:
                self.tau_max[k] = float(max(t_grid))
            except Exception:
                self.tau_max[k] = 0.0

    def _select_mode(self, v_ms: float, tau_nm: float) -> str:
        mode = str(self.drive_mode or 'default').lower()
        if mode in ('eco', 'power'):
            return mode
        # auto
        eco_max = self.tau_max.get('eco', self.tau_max.get('default', 0.0))
        margin = float(self.drive_mode_tau_margin or 0.0)
        if tau_nm > (eco_max + margin):
            return 'power' if 'power' in self.maps_drive else 'default'
        return 'eco' if 'eco' in self.maps_drive else 'default'

    def select_drive_mode(self, v_ms: float, tau_nm: float) -> str:
        return self._select_mode(v_ms, abs(tau_nm))

    def R_int(self, T_C, z):
        if _is_symbolic(T_C) or _is_symbolic(z):
            # CasADi cannot use the pandas-backed map interpolator.  Keep this
            # fallback neutral in SoC rather than inventing an unmeasured edge
            # shape; the numeric replay still uses the full fitted map.
            resistance = self._rint_symbolic_reference_ohm * float(self.p.rint_scale)
        else:
            # Lookup-domain clamping only selects the nearest measured map
            # edge.  It must not be confused with clipping resistance itself.
            temperature_lookup = float(np.clip(T_C, self.Tg[0], self.Tg[-1]))
            soc_lookup = float(np.clip(z, self.zg[0], self.zg[-1]))
            resistance = float(self.p.rint_scale) * float(
                bilinear_interp(
                    self.Tg,
                    self.zg,
                    self.Rmap,
                    temperature_lookup,
                    soc_lookup,
                )
            )
        minimum = max(0.0, float(self.p.rint_physical_min_ohm))
        maximum = float(self.p.rint_physical_max_ohm)
        if _is_symbolic(resistance):
            resistance = ca.fmax(minimum, resistance)
            return ca.fmin(maximum, resistance) if maximum > 0.0 else resistance
        if maximum > 0.0:
            return float(np.clip(resistance, minimum, maximum))
        return max(minimum, float(resistance))

    def R_polarization(self, T_C, z):
        if not self.r1_map:
            return max(0.0, float(self.p.r_polarization_ohm))
        if _is_symbolic(T_C) or _is_symbolic(z):
            return max(0.0, float(self._r1_symbolic_reference_ohm))
        return max(
            0.0,
            float(
                bilinear_interp(
                    self.R1Tg,
                    self.R1zg,
                    self.R1map,
                    float(np.clip(T_C, self.R1Tg[0], self.R1Tg[-1])),
                    float(np.clip(z, self.R1zg[0], self.R1zg[-1])),
                )
            ),
        )

    def polarization_tau(self, T_C, z):
        if not self.tau_map:
            return max(1.0e-6, float(self.p.polarization_tau_sec))
        if _is_symbolic(T_C) or _is_symbolic(z):
            return max(1.0e-6, float(self._tau_symbolic_reference_sec))
        return max(
            1.0e-6,
            float(
                bilinear_interp(
                    self.tauTg,
                    self.tauzg,
                    self.tau_map_values,
                    float(np.clip(T_C, self.tauTg[0], self.tauTg[-1])),
                    float(np.clip(z, self.tauzg[0], self.tauzg[-1])),
                )
            ),
        )

    def pv_balance(self, G_poa, T_cell_C):
        symbolic = _is_symbolic(G_poa) or _is_symbolic(T_cell_C)
        if symbolic:
            # Map interpolation is numeric. Keep the symbolic optimization
            # path differentiable by using the map's calibrated reference
            # model, as is done for the symbolic drive-efficiency path.
            eta_panel = self.p.pv_eta_ref * (
                1.0 + self.p.pv_mu_p * (T_cell_C - 25.0)
            )
            eta_panel = ca.fmax(0.0, eta_panel)
        elif self.panel_eff_map:
            eta_panel = bilinear_interp(self.Gg, self.Tcg, self.Z_panel, float(G_poa), float(T_cell_C))
            eta_panel = max(0.0, float(eta_panel))
        else:
            eta_panel = self.p.pv_eta_ref*(1.0+self.p.pv_mu_p*(T_cell_C-25.0))
            eta_panel = max(0.0, float(eta_panel))
        eta_panel *= float(self.p.panel_gain)
        P_pv_raw = eta_panel*self.p.pv_area*G_poa
        if symbolic:
            eta_mppt = float(self.p.mppt_eta)
        elif self.mppt_eff_map:
            eta_mppt = bilinear_interp(self.Gm, self.Tm, self.Z_mppt, float(G_poa), float(T_cell_C))
            eta_mppt = max(0.0, float(eta_mppt))
        else:
            eta_mppt = float(self.p.mppt_eta)
        P_pv_unlimited = eta_mppt*P_pv_raw
        power_limit_w = max(0.0, float(self.p.pv_power_limit_w))
        if power_limit_w > 0.0:
            if symbolic:
                P_pv = ca.fmin(P_pv_unlimited, power_limit_w)
            else:
                P_pv = min(float(P_pv_unlimited), power_limit_w)
        else:
            P_pv = P_pv_unlimited
        return dict(
            eta_panel=eta_panel,
            eta_mppt=eta_mppt,
            P_pv_raw=P_pv_raw,
            P_pv_unlimited=P_pv_unlimited,
            P_pv_limit_loss=P_pv_unlimited-P_pv,
            P_pv=P_pv,
        )

    def pv_power_mppt(self, G_poa, T_cell_C):
        return self.pv_balance(G_poa, T_cell_C)['P_pv']

    def _scaled_slope_pct(self, slope_pct):
        return slope_pct * float(self.p.grade_scale)

    def charge_efficiency(self, P_pack) -> float:
        try:
            p_pack = float(P_pack)
        except Exception:
            return 1.0
        return float(self.p.eta_charge) if p_pack < 0.0 else 1.0

    def soc_step(
        self,
        z: float,
        P_pack: float,
        dt_sec: float,
        *,
        current_a: float | None = None,
        Tbat_C: float = 25.0,
    ) -> float:
        """Advance SoC using the profile's declared state definition.

        A positive ``Q_nom_Ah`` selects charge SoC and therefore coulomb
        counting, which is consistent with an OCV-vs-SoC map.  Legacy
        profiles that do not declare pack capacity retain energy integration
        so existing non-solar profiles are not silently reinterpreted.
        """
        eta = self.charge_efficiency(P_pack)
        q_nom_ah = float(self.p.Q_nom_Ah)
        if q_nom_ah > 0.0:
            current = (
                float(current_a)
                if current_a is not None
                else float(self.battery_iv(P_pack, z, Tbat_C)["I"])
            )
            return float(z) - eta * current * float(dt_sec) / (3600.0 * q_nom_ah)
        return float(z) - eta * (float(P_pack) * float(dt_sec) / 3600.0) / max(float(self.p.E_nom_Wh), 1.0e-6)

    def ocv_from_soc(self, z):
        if _is_symbolic(z):
            z_clamped = ca.fmin(self.p.soc_max, ca.fmax(self.p.soc_min, z))
            return self.p.V_min + (self.p.V_max - self.p.V_min) * z_clamped
        zc = float(np.clip(z, self.p.soc_min, self.p.soc_max))
        if not self.ocv_soc_map:
            return self.p.V_min + (self.p.V_max - self.p.V_min) * zc
        return float(np.interp(zc, self.soc_grid, self.ocv_grid))

    def load_ocv_map(self, path: str) -> bool:
        try:
            self.soc_grid, self.ocv_grid = read_1d_map(path)
            self.ocv_soc_map = True
            return True
        except Exception:
            self.ocv_soc_map = None
            return False

    def air_density(self, ambient_temp_c=None, elevation_m=0.0):
        """Return dry-air density from the configured atmosphere model.

        The ideal-gas-altitude mode uses the ISA tropospheric pressure law and
        measured ambient temperature. ``rho`` remains the explicit fallback so
        old profiles retain bit-for-bit constant-density behavior.
        """
        if str(self.p.air_density_mode or 'constant').lower() != 'ideal_gas_altitude':
            return float(self.p.rho)
        if ambient_temp_c is None:
            return float(self.p.rho)
        temperature_k = max(180.0, float(ambient_temp_c) + 273.15)
        altitude = float(np.clip(elevation_m, -500.0, 11000.0))
        pressure_ratio = max(0.05, 1.0 - 0.0065 * altitude / 288.15) ** 5.255877
        pressure_pa = max(1000.0, float(self.p.air_density_reference_pressure_pa)) * pressure_ratio
        return float(pressure_pa / (287.05 * temperature_k))

    def resistive_forces(
        self,
        v_ms,
        slope_pct,
        headwind_ms=0.0,
        *,
        ambient_temp_c=None,
        elevation_m=0.0,
        air_density_kgm3=None,
    ):
        rho = (
            self.air_density(ambient_temp_c, elevation_m)
            if air_density_kgm3 is None
            else air_density_kgm3
        )
        if _is_symbolic(v_ms) or _is_symbolic(slope_pct) or _is_symbolic(headwind_ms):
            v_rel = ca.fmax(0.0, v_ms + headwind_ms)
            theta = ca.atan(self._scaled_slope_pct(slope_pct) / 100.0)
            F_aero = 0.5 * rho * self.p.CdA * v_rel ** 2
            N = self.p.m * self.p.g * ca.cos(theta)
            Crr_eff = self.p.Crr
            if self.p.Crr_per_wheel and self.p.wheel_count:
                Crr_eff = self.p.Crr_per_wheel * float(self.p.wheel_count)
            F_roll = Crr_eff * N
            F_grade = self.p.m * self.p.g * ca.sin(theta)
            F_total = F_aero + F_roll + F_grade
            return dict(F_aero=F_aero, F_roll=F_roll, F_grade=F_grade,
                        F_total=F_total, theta=theta, v_rel_ms=v_rel,
                        air_density_kgm3=rho,
                        normal_force_n=N, Crr_eff=Crr_eff,
                        slope_scaled_pct=self._scaled_slope_pct(slope_pct))
        v_rel = max(0.0, float(v_ms) + float(headwind_ms))
        theta = math.atan(float(self._scaled_slope_pct(slope_pct)) / 100.0)
        F_aero = 0.5 * float(rho) * self.p.CdA * v_rel ** 2
        N = self.p.m * self.p.g * math.cos(theta)
        Crr_eff = self.p.Crr
        if self.p.Crr_per_wheel and self.p.wheel_count:
            Crr_eff = self.p.Crr_per_wheel * float(self.p.wheel_count)
        F_roll = Crr_eff * N
        F_grade = self.p.m * self.p.g * math.sin(theta)
        F_total = F_aero + F_roll + F_grade
        return dict(F_aero=F_aero, F_roll=F_roll, F_grade=F_grade,
                    F_total=F_total, theta=theta, v_rel_ms=v_rel,
                    air_density_kgm3=float(rho),
                    normal_force_n=N, Crr_eff=Crr_eff,
                    slope_scaled_pct=float(self._scaled_slope_pct(slope_pct)))

    def battery_iv(self, P_pack, z, Tbat_C, polarization_v=None):
        OCV = self.ocv_from_soc(z)
        symbolic = (
            _is_symbolic(P_pack)
            or _is_symbolic(z)
            or _is_symbolic(Tbat_C)
            or _is_symbolic(polarization_v)
        )
        Rint = self.R_int(Tbat_C, z)
        Rline = 0.0 if bool(self.p.rint_includes_series_path) else float(self.p.r_line_ohm)
        Rpolarization = self.R_polarization(Tbat_C, z)
        polarization_tau_sec = self.polarization_tau(Tbat_C, z)
        steady_state = polarization_v is None
        # Planner intervals are much longer than tau and use the steady-state
        # branch. Execution/replay passes V1 explicitly and solves against R0.
        polarization_drop_v = 0.0
        if steady_state:
            Rtot = Rint + Rline + Rpolarization
            effective_ocv = OCV
        else:
            Rtot = Rint + Rline
            polarization_drop_v = polarization_v
            effective_ocv = OCV - polarization_drop_v
        a = Rtot
        b = -effective_ocv
        c = P_pack
        if symbolic:
            disc = ca.fmax(b * b - 4 * a * c, 0.0)
            I = (effective_ocv - ca.sqrt(disc)) / (2 * Rtot)
        else:
            disc = max(float(b * b - 4 * a * c), 0.0)
            I = (float(effective_ocv) - math.sqrt(disc)) / (2 * float(Rtot))
        if steady_state:
            polarization_drop_v = I * Rpolarization
        V = OCV - polarization_drop_v - I * (Rint + Rline)
        return dict(I=I, V=V, OCV=OCV, Rint=Rint, Rline=Rline,
                    Rpolarization=Rpolarization,
                    polarization_v=polarization_drop_v,
                    polarization_steady_state=steady_state,
                    polarization_tau_sec=polarization_tau_sec,
                    Rtotal=Rtot,
                    Rsteady=Rint + Rline + Rpolarization,
                    iv_discriminant=disc)

    def mech_power(
        self,
        v_ms,
        slope_pct,
        headwind_ms=0.0,
        inertial_power_w=0.0,
        *,
        ambient_temp_c=None,
        elevation_m=0.0,
    ):
        forces = self.resistive_forces(
            v_ms,
            slope_pct,
            headwind_ms,
            ambient_temp_c=ambient_temp_c,
            elevation_m=elevation_m,
        )
        # Aerodynamic force depends on air-relative speed, while wheel work is
        # force times ground speed. This matches the identification model.
        return forces['F_total'] * v_ms + inertial_power_w

    def auxiliary_power(self, aux_power_w=None):
        if aux_power_w is not None:
            return max(0.0, float(aux_power_w))
        if self.aux_power_override_w is not None:
            return max(0.0, float(self.aux_power_override_w))
        return max(0.0, float(self.p.P_aux))

    def scheduled_auxiliary_power(self, *, is_driving: bool, irradiance_wm2: float) -> float:
        if is_driving:
            return self.auxiliary_power()
        if float(irradiance_wm2) <= max(0.0, float(self.p.aux_night_ghi_threshold_wm2)):
            return max(0.0, float(self.p.P_aux_night))
        if self.aux_power_override_w is not None:
            return self.auxiliary_power()
        return max(0.0, float(self.p.P_aux_stopped))

    def torque_from_mech(self, P_mech, v_ms, wheel_radius=None, ratio=None):
        if wheel_radius is None:
            wheel_radius = self.p.wheel_radius
        if ratio is None:
            ratio = self.p.gear_ratio
        eps=1e-3
        omega_w = v_ms/wheel_radius
        T_w = P_mech/(omega_w+eps)
        T_m = T_w/ratio
        return T_m, omega_w*ratio

    def electrical_balance(self, v_ms, slope_pct, z, Tbat_C, G_poa, Tcell_C,
                           headwind_ms=0.0, aux_power_w=None, inertial_power_w=0.0,
                           ambient_temp_c=None, elevation_m=0.0,
                           battery_polarization_v=None):
        pv = self.pv_balance(G_poa, Tcell_C)
        P_pv = pv['P_pv']
        road_forces = self.resistive_forces(
            v_ms,
            slope_pct,
            headwind_ms,
            ambient_temp_c=ambient_temp_c,
            elevation_m=elevation_m,
        )
        P_road_load = road_forces['F_total'] * v_ms
        P_mech_wheel = P_road_load + inertial_power_w
        symbolic = (
            _is_symbolic(P_mech_wheel)
            or _is_symbolic(z)
            or _is_symbolic(Tbat_C)
            or _is_symbolic(inertial_power_w)
        )
        if symbolic:
            P_mech_pos = ca.fmax(P_mech_wheel, 0.0)
            P_mech_neg = ca.fmax(-P_mech_wheel, 0.0)
        else:
            P_mech_pos = max(float(P_mech_wheel), 0.0)
            P_mech_neg = max(-float(P_mech_wheel), 0.0)
        Tm_drv, omega_m = self.torque_from_mech(P_mech_pos, v_ms)
        eff_drv = self.eff_drive(v_ms, Tm_drv)
        P_dc_to_drv = P_mech_pos/(eff_drv*self.p.gear_eta*self.p.inverter_eta)
        Tm_reg, _ = self.torque_from_mech(P_mech_neg, v_ms)
        eff_reg = self.eff_regen(v_ms, Tm_reg)
        regen_utilization = float(np.clip(self.p.regen_utilization, 0.0, 1.0))
        P_reg_to_dc = regen_utilization*eff_reg*self.p.gear_eta*self.p.inverter_eta*P_mech_neg
        P_aux = self.auxiliary_power(aux_power_w)
        P_pack = P_dc_to_drv - P_reg_to_dc + P_aux - P_pv
        iv = self.battery_iv(P_pack, z, Tbat_C, polarization_v=battery_polarization_v)
        OCV = iv['OCV']; Rint = iv['Rint']; Rline = iv['Rline']; Rpolarization = iv['Rpolarization']; Rtot = iv['Rtotal']
        disc = iv['iv_discriminant']; I = iv['I']; V = iv['V']
        losses_line = I*I*Rline
        losses_rint = I*I*Rint
        if battery_polarization_v is None:
            losses_polarization = I*I*Rpolarization
        elif _is_symbolic(Rpolarization) or _is_symbolic(iv['polarization_v']):
            losses_polarization = ca.if_else(
                Rpolarization > 1.0e-12,
                iv['polarization_v'] * iv['polarization_v'] / Rpolarization,
                0.0,
            )
        else:
            losses_polarization = (
                float(iv['polarization_v']) ** 2 / float(Rpolarization)
                if float(Rpolarization) > 1.0e-12
                else 0.0
            )
        losses_int = losses_rint + losses_polarization
        eta_charge = self.charge_efficiency(P_pack)
        return dict(P_pv=P_pv, P_pv_raw=pv['P_pv_raw'],
                    P_pv_unlimited=pv['P_pv_unlimited'],
                    P_pv_limit_loss=pv['P_pv_limit_loss'],
                    eta_panel=pv['eta_panel'], eta_mppt=pv['eta_mppt'],
                    P_mech=P_mech_wheel, P_mech_wheel=P_mech_wheel,
                    P_road_load=P_road_load, P_inertia=inertial_power_w,
                    P_aux=P_aux,
                    P_pack=P_pack, I=I, V=V,
                    losses_line=losses_line, losses_int=losses_int,
                    losses_rint=losses_rint,
                    losses_polarization=losses_polarization,
                    OCV=OCV, Rint=Rint, Rline=Rline,
                    Rpolarization=Rpolarization,
                    polarization_v=iv['polarization_v'],
                    polarization_tau_sec=iv['polarization_tau_sec'],
                    polarization_steady_state=iv['polarization_steady_state'],
                    Rtotal=Rtot, Rsteady=iv['Rsteady'],
                    iv_discriminant=disc, eta_charge=eta_charge,
                    P_dc_to_drv=P_dc_to_drv, P_reg_to_dc=P_reg_to_dc,
                    eff_drv=eff_drv, eff_reg=eff_reg,
                    torque_drive_nm=Tm_drv, torque_regen_nm=Tm_reg,
                    omega_motor_radps=omega_m,
                    omega_wheel_radps=omega_m/max(float(self.p.gear_ratio), 1.0e-9))
