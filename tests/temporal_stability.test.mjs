import assert from "node:assert/strict";
import test from "node:test";

import { processExpressions } from "../web/faceexpr.js";
import { ARKIT } from "../web/rigdef.js";
import {
  HEAD_CENTER,
  qFromRotVec,
  qrot,
  qangleDeg,
  smoothTrack,
} from "../web/tracker.js";

const RAD = Math.PI / 180;
const IDENTITY = [0, 0, 0, 1];

function solvedPose(yawDegrees, visibleCentre = [0, -20, 1060]) {
  const q = qFromRotVec([0, yawDegrees * RAD, 0]);
  const offset = qrot(q, HEAD_CENTER);
  return {
    ok: true,
    q,
    t: visibleCentre.map((v, i) => v - offset[i]),
    err: 0.02,
    conf: 0.95,
    sparse: false,
    person: 0,
  };
}

function visibleCentre(pose) {
  const offset = qrot(pose.q, HEAD_CENTER);
  return pose.t.map((v, i) => v + offset[i]);
}

test("turn smoothing keeps the rigid head centre stuck to the face", () => {
  const centre = [15, -12, 1040];
  const rows = Array.from({ length: 25 }, (_, i) => solvedPose(i < 12 ? 0 : 38, centre));
  const out = smoothTrack({ start: 0, end: rows.length - 1, rows }, { turn: 3, move: 3, depth: 6 });

  assert.ok(out);
  assert.ok(out.some((p) => qangleDeg(p.q, IDENTITY) > 2), "the turn should still be animated");
  for (const pose of out) {
    const c = visibleCentre(pose);
    assert.ok(Math.hypot(c[0] - centre[0], c[1] - centre[1]) < 1e-6);
    assert.ok(Math.abs(c[2] - centre[2]) < 1e-6);
  }
});

test("an isolated otherwise-valid pose jump is strongly down-weighted", () => {
  const rows = Array.from({ length: 21 }, () => solvedPose(0));
  rows[10] = solvedPose(20);
  rows[10].t[0] += 30;
  const out = smoothTrack({ start: 0, end: rows.length - 1, rows }, { turn: 2.5, move: 3, depth: 6 });
  const c = visibleCentre(out[10]);

  assert.ok(qangleDeg(out[10].q, IDENTITY) < 1, "one-frame turn impulse should not shake the head");
  assert.ok(Math.abs(c[0]) < 1, "one-frame position impulse should not unstick the head");
});

function expressionFrames(count = 15) {
  return Array.from({ length: count }, () => ({
    v: new Array(ARKIT.length).fill(0),
    yaw: 0,
    pitch: 0,
    size: 180,
    g: 0,
  }));
}

const settings = { neutral: 0, strength: {}, smooth: {}, limit: 1 };

test("expression stabilization rejects an isolated shape spike but keeps sustained motion", () => {
  const jaw = ARKIT.indexOf("jawOpen");
  const spike = expressionFrames();
  spike[7].v[jaw] = 0.8;
  const a = processExpressions(spike, settings);

  const held = expressionFrames();
  for (let i = 5; i <= 9; i++) held[i].v[jaw] = 0.8;
  const b = processExpressions(held, settings);

  assert.ok(a.values[7 * ARKIT.length + jaw] < 0.05, "isolated MediaPipe impulse should be suppressed");
  assert.ok(b.values[7 * ARKIT.length + jaw] > 0.75, "a real sustained jaw action should remain strong");
});

test("one-frame blinks remain sharp", () => {
  const blink = ARKIT.indexOf("eyeBlinkLeft");
  const frames = expressionFrames();
  frames[7].v[blink] = 1;
  const out = processExpressions(frames, settings);

  assert.ok(out.values[7 * ARKIT.length + blink] > 0.4);
});
