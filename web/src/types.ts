export type Fault = "normal" | "foreign_object" | "detuning" | "cooling_fault" | "meter_fault";

export interface Point {
  second: number;
  p_out: number;
  efficiency: number | null;
  t1: number;
  object_prob: number;
  object_temp: number | null;
}

export interface Device {
  id: string;
  charger: string;
  rated_w: number;
  session: number;
  power_cut: boolean;
  active: Fault[];
  probs: Record<Fault, number>;
  thresholds: Record<string, number>;
  latest: Point | null;
}

export interface GuardEvent {
  created: number;
  device_id: string;
  session: number;
  second: number;
  kind: Fault;
  message: string;
  object_temp: number | null;
}

export const FAULT_LABEL: Record<Fault, string> = {
  normal: "Healthy",
  foreign_object: "Metal object",
  detuning: "Tuning drift",
  cooling_fault: "Blocked cooling",
  meter_fault: "Faulty power meter",
};
