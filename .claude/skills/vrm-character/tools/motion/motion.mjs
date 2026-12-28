// VRM を three-vrm で読みこみ、崩れやすい姿勢をとらせて、骨の行列を書き出す。
//   node motion.mjs モデル.vrm 動き.json [--set all|arms|legs] [--only 名前,名前]
// 書き出した json は、look.py --motion と skinout.py --motion に渡す。読みこめない VRM なら、ここで止まる。
// 揺れ物は、姿勢に入ってから落ち着くまで計算した後の形を書き出す。
import fs from 'fs';
globalThis.self = globalThis; globalThis.ProgressEvent = class {};
globalThis.createImageBitmap = async () => ({ width: 4, height: 4, close() {} });
globalThis.document = { createElementNS: () => ({ addEventListener(e, f) { if (e === 'load') setTimeout(f, 0); }, removeEventListener() {}, set src(x) {}, width: 4, height: 4 }), createElement: () => ({ getContext: () => null }) };
const T = await import('three'); const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js'); const { VRMLoaderPlugin, VRMUtils } = await import('@pixiv/three-vrm');
const a = process.argv.slice(2); const opt = (k, d) => { const i = a.indexOf(k); return i < 0 ? d : a.splice(i, 2)[1]; };
const set = opt('--set', 'all'), only = opt('--only', ''); const [file, out] = a; const D = Math.PI / 180;

// 左の角度で書く。{骨: [[軸, 度], ...]}。先に書いた物ほど外側。右は y と z を反対にする
const down = { Shoulder: [['z', -6]], UpperArm: [['z', -66]], LowerArm: [['z', -5]] };
const side = (o, s) => Object.fromEntries(Object.entries(o).map(([n, r]) => [(s > 0 ? 'left' : 'right') + n, r.map(([x, d]) => [x, x === 'x' ? d : d * s])]));
const both = o => ({ ...side({ ...down, ...o }, 1), ...side({ ...down, ...o }, -1) }), lr = (l, r) => ({ ...side({ ...down, ...l }, 1), ...side({ ...down, ...r }, -1) });
const bend = d => ({ spine: [['x', d * .35]], chest: [['x', d * .35]], upperChest: [['x', d * .3]], neck: [['x', -d * .2]] }), twist = d => ({ spine: [['y', d * .35]], chest: [['y', d * .35]], upperChest: [['y', d * .3]] });
const leg = (l, r) => ({ ...both({}), ...side({ UpperLeg: [['x', l[0]]], LowerLeg: [['x', l[1]]] }, 1), ...side({ UpperLeg: [['x', r[0]]], LowerLeg: [['x', r[1]]] }, -1) });
const arms = {
  腕を下ろす: both({}), 肩をすくめる: both({ Shoulder: [['z', 20]], UpperArm: [['z', -84]] }), 肩を前へ: both({ Shoulder: [['y', -18], ['z', 6]], UpperArm: [['y', -20], ['z', -62]] }), 腕を斜め下: both({ Shoulder: [['z', 4]], UpperArm: [['z', -45]] }),
  ばんざい: both({ Shoulder: [['z', 22]], UpperArm: [['z', 66]] }), 腕を斜め上: both({ Shoulder: [['z', 25]], UpperArm: [['z', 40]] }), のびをする: { ...lr({ Shoulder: [['z', 22]], UpperArm: [['z', 62]], LowerArm: [['z', 12]] }, { Shoulder: [['z', 8], ['y', -10]], UpperArm: [['y', -55], ['z', -40]], LowerArm: [['y', -128]] }), head: [['z', -10]], spine: [['z', 4]] },
  ひじを曲げる: both({ UpperArm: [['y', -35], ['z', -52]], LowerArm: [['y', -130]] }), 腕を組む: both({ Shoulder: [['y', -15]], UpperArm: [['y', -88], ['z', -28]], LowerArm: [['y', -60]] }), 前に上げる: both({ Shoulder: [['y', -10], ['z', 12]], UpperArm: [['y', -80], ['z', 30]] }),
  腕を後ろへ: both({ UpperArm: [['x', 28], ['z', -66]] }), 腕を前へ: both({ UpperArm: [['x', -28], ['z', -66]] }), 腕をひねる内: both({ UpperArm: [['z', -68], ['x', 60]] }), 腕をひねる外: both({ UpperArm: [['z', -68], ['x', -60]] }), 後ろで手を組む: both({ Shoulder: [['y', 12]], UpperArm: [['y', 30], ['z', -56]], LowerArm: [['y', -40]] }),
  ひねって上げる: { ...lr({ Shoulder: [['z', 22]], UpperArm: [['z', 60]] }, {}), ...twist(35) }, おじぎ: { ...both({}), ...bend(40) }, 横を向く: { ...both({}), neck: [['y', 15]], head: [['y', 40]] }, うなずく: { ...both({}), head: [['x', 25]] }, 見上げる: { ...both({}), head: [['x', -22]] },
};
const legs = { 座る: leg([-85, 85], [-85, 85]), 歩く左: leg([-28, 10], [22, 30]), 歩く右: leg([22, 30], [-28, 10]), 大またで歩く: leg([-40, 15], [30, 40]), 片足を上げる: leg([-65, 70], [0, 0]), 足を開く: { ...both({}), ...side({ UpperLeg: [['z', 18]] }, 1), ...side({ UpperLeg: [['z', 18]] }, -1) } };
let P = set === 'arms' ? arms : set === 'legs' ? legs : { ...arms, ...legs }; if (only) P = Object.fromEntries(only.split(',').map(k => [k, P[k]]));

const b = fs.readFileSync(file); const l = new GLTFLoader(); l.register(p => new VRMLoaderPlugin(p)); const g = await l.parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), ''); const v = g.userData.vrm; if (!v) throw new Error('VRM として読みこめませんでした'); if (v.meta?.metaVersion === '0') VRMUtils.rotateVRM0(v);
const s = new T.Scene(); s.add(v.scene); const ax = { x: new T.Vector3(1, 0, 0), y: new T.Vector3(0, 1, 0), z: new T.Vector3(0, 0, 1) }; const all = [...new Set(Object.values({ ...arms, ...legs }).flatMap(Object.keys))]; const bone = n => v.humanoid.getNormalizedBoneNode(n); const R = {};
const pose = (p, t) => { for (const n of all) { const o = bone(n); if (!o) continue; o.quaternion.identity(); for (const [x, d] of p[n] || []) o.quaternion.multiply(new T.Quaternion().setFromAxisAngle(ax[x], d * D * t)); } };
for (const k in P) {
  pose(P[k], 0); v.springBoneManager?.reset(); for (let i = 1; i <= 40; i++) { pose(P[k], i / 40); v.update(1 / 60); } for (let i = 0; i < 160; i++) v.update(1 / 60);
  v.scene.updateMatrixWorld(true); const M = {}; let bad = 0; v.scene.traverse(o => { if (o.isBone || o.name) { M[o.name] = o.matrixWorld.elements.map(x => +x.toFixed(6)); if (!o.matrixWorld.elements.every(Number.isFinite)) bad++; } }); if (bad) console.log(`× ${k}: 骨の行列に数でない値 ${bad}`); R[k] = M;
}
fs.writeFileSync(out, JSON.stringify(R)); const ex = v.expressionManager ? Object.keys(v.expressionManager.expressionMap) : []; console.log(`読みこみ成功。姿勢 ${Object.keys(R).length} / 表情 ${ex.length} (${ex.join(' ')}) / 揺れ物の骨 ${v.springBoneManager?.joints.size ?? 0}`);
