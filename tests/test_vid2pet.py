"""python -m unittest discover tests

只用合成的小图和仓库里已有的素材。整条流程那一项要转一段 960×540 的视频，约半分钟。"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools')]
import restore                                                               # noqa: E402
from vid2pet import align, canvas, clip, look, matte, media, pack, pipeline, qa, screen, synth, temporal   # noqa: E402
from vid2pet.__main__ import check                                            # noqa: E402
from vid2pet.imgops import F, blur, fill, grow, label, shrink                 # noqa: E402


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)


class Small(unittest.TestCase):
    def test_16帧每秒是62和63交替_总时长不走样(self):
        self.assertEqual(canvas.fps_durations(5), [62, 63, 62, 63, 62])
        self.assertEqual(sum(canvas.fps_durations(16)), 1000)
        self.assertEqual(sum(canvas.fps_durations(160)), 10000)

    def test_连通块与膨胀(self):
        m = np.zeros((9, 12), bool)
        m[1, 1:4] = m[2, 4] = m[6:8, 8:10] = True            # 斜着相接也算一块
        ids, area = label(m)
        self.assertEqual(sorted(area[1:].tolist()), [4, 4])
        self.assertEqual(ids[1, 1], ids[2, 4])
        one = np.zeros((41, 41), bool)
        one[20, 20] = True
        for r in (1, 2, 5, 7, 12):
            self.assertEqual(grow(one, r).sum(), (2 * r + 1) ** 2)
            self.assertTrue((shrink(grow(one, r), r) == one).all())

    def test_缩放按边缘坐标换算_非整数倍也不偏(self):
        w, h = 60, 40
        y, x = np.mgrid[0:400, 0:600]
        big = np.stack([x + .5, y + .5], -1).astype(F)
        for kernel in canvas.KERNELS:
            out = canvas.resample(big, (h, w), 3.55, 21.3, 8.7, kernel)
            self.assertAlmostEqual(float(out[20, 30, 0]), 30.5 * 3.55 + 21.3, 1)
            self.assertAlmostEqual(float(out[20, 30, 1]), 20.5 * 3.55 + 8.7, 1)

    def test_预乘缩放_透明处的颜色不会混进毛边(self):
        a = np.zeros((40, 40), F)
        a[:, 20:] = 1
        c = np.zeros((40, 40, 3), F)
        c[:, :20] = (0, 1, 0)                                 # 透明处放刺眼的绿
        c[:, 20:] = .8
        out = canvas.to_canvas(a, c, canvas.Place(3.3, .4, .2), (12, 12))
        seen = out[..., 3] > 0
        self.assertTrue((np.abs(out[..., :3][seen].astype(int) - 204) <= 1).all())
        self.assertEqual(int(out[..., :3][~seen].max()), 0)

    def test_缺的颜色由周围补_有的保持原样(self):
        c = np.full((32, 48, 3), .5, F)
        c[:, 24:] = .7
        w = np.zeros((32, 48), F)
        w[:, :6] = w[:, 42:] = 1
        out = fill(c, w)
        self.assertLess(np.abs(out - c)[w > 0].max(), 1e-3)
        self.assertTrue(((out > .49) & (out < .71)).all())

    def test_挑一段完整的动作_首尾回到原样(self):
        pts = np.cumsum([0] + [33.3, 41.7, 25] * 20)[:50].tolist()
        rest = np.zeros((20, 20), F)
        eye = np.zeros((20, 20), F)
        eye[8:12, 8:12] = 1
        amount = np.interp(np.arange(50), [0, 15, 24, 33, 49], [0, 0, 1, 0, 0])
        rng = np.random.default_rng(0)
        thumbs = [rest + eye * a * .3 + rng.normal(0, .001, rest.shape).astype(F) for a in amount]
        a, b, why = clip.choose(thumbs, np.ones_like(rest, bool), pts, rest)
        self.assertTrue(11 <= a <= 17 and 31 <= b <= 37, (a, b))
        self.assertLess(why['start_end_rms'], 1)
        picks = clip.pick(pts, a, b, 16)
        self.assertEqual((picks[0], picks[-1]), (a, b))
        at = np.array([pts[i] for i in picks]) - pts[a]
        self.assertLess(np.abs(at - np.arange(len(picks)) * 62.5).max(), 45)  # 变帧率也按真实时间走
        with self.assertRaises(SystemExit):
            clip.choose(thumbs[:26], np.ones_like(rest, bool), pts, rest)     # 没睁开眼就断了
        with self.assertRaises(SystemExit):
            clip.choose([rest + rng.normal(0, .001, rest.shape) for _ in range(20)], np.ones_like(rest, bool), pts, rest)

    def test_镜头漂移和落位算得准_不受猫自己动的影响(self):
        rng = np.random.default_rng(3)
        art = blur(rng.random((220, 300)).astype(F), 2) * 4 % 1
        for want in (canvas.Place(1.0021, 2.3, -1.6), canvas.Place(.9987, -.7, 3.1)):
            moved = canvas.resample(art, art.shape, 1 / want.scale, -want.left / want.scale, -want.top / want.scale, 'cubic')
            moved[60:110, 120:180] = blur(rng.random((50, 60)).astype(F), 2)   # 这一块自己变了
            w = np.zeros(art.shape, F)
            w[20:-20, 20:-20] = 1
            got, match = align.camera(art, moved, w)
            p, q = got, want
            self.assertLess(np.hypot(p.scale * 150 + p.left - q.scale * 150 - q.left, p.scale * 110 + p.top - q.scale * 110 - q.top), .12)
            self.assertGreater(match, .9)


def scene(back, tone=(.82, .76, .68), noise=.004, shadow=False):
    """一个毛茸茸的圆：实心身体加一圈细毛。shadow 在底下加一片柔和的影子。"""
    h = w = 340
    y, x = np.mgrid[0:h, 0:w].astype(F) + .5
    r = np.hypot(y - 170, x - 170)
    a = np.clip((92 - r) / 3 + .5, 0, 1)
    a = np.maximum(a, synth.strands(a, 160, 230 if shadow else 400) * .9)
    rng = np.random.default_rng(5)
    grain = blur(rng.normal(0, 1, (h, w)).astype(F), 1.5)
    f = np.array(tone, F) * (1 + .1 * grain / grain.std() * .6)[..., None]
    b = np.broadcast_to(np.array(back, F), (h, w, 3))
    if shadow:
        b = b * (1 - .35 * np.exp(-((y - 268) / 20) ** 2) * np.clip((95 - np.abs(x - 170)) / 30, 0, 1))[..., None]
    return np.clip(f * a[..., None] + b * (1 - a[..., None]) + rng.normal(0, noise, (h, w, 3)), 0, 1).astype(F), a.astype(F), b


class Matte(unittest.TestCase):
    def run_one(self, back):
        rgb, truth, plate = scene(back)
        st = matte.Settings()
        mask, s, _, _ = matte.rough(rgb, st)
        noise = matte.noise_level(rgb, ~grow(mask, 40))
        alpha, _, _ = matte.fur(rgb, s, noise, mask, st)
        simple, _, _ = matte.key(rgb, s, noise, mask, st)
        return rgb, truth, plate, alpha, simple, noise

    def test_灰底和近白底_毛边都比纯色键准_细毛留得住(self):
        for back in ((.59, .6, .605), (.95, .93, .9), (.27, .67, .35)):
            _, truth, _, alpha, simple, _ = self.run_one(back)
            a, b = qa.edge_error(alpha, truth), qa.edge_error(simple, truth)
            self.assertLess(a['edge_mae'], .75 * b['edge_mae'], back)
            self.assertLess(a['edge_mae'], 20, back)
            self.assertGreater(a['hair'], .7, back)
            self.assertLess(a['haze'], 6, back)
            self.assertTrue((alpha[130:210, 130:210] > .99).all())           # 身体里没有洞

    def test_脚下的影子不算猫_贴地的毛还在(self):
        rgb, truth, _ = scene((.59, .6, .605), shadow=True)
        st = matte.Settings()
        mask, s, _, shadow = matte.rough(rgb, st)
        self.assertGreater(int(shadow.sum()), 1500)
        self.assertLess(int((shadow & (truth > .5)).sum()), 20)
        noise = matte.noise_level(rgb, ~grow(mask, 40))
        alpha, _, _ = matte.fur(rgb, matte.shaded(rgb, s, ~grow(mask, st.reach), shadow), noise, mask, st)
        below = (truth < .004) & (np.arange(340)[:, None] > 264) & grow(shadow, 3)
        self.assertLess(float(alpha[below].mean()), .03)
        low = (truth > .9) & (np.arange(340)[:, None] > 235)
        self.assertGreater(float(alpha[low].mean()), .95)
        self.assertFalse(matte.rough(scene((.59, .6, .605))[0], st)[3].any())      # 没有影子就不该认出影子

    def test_去溢色_毛边里不剩背景色(self):
        rgb, truth, plate, alpha, _, noise = self.run_one((.27, .67, .35))
        c = matte.foreground(rgb, plate, alpha, noise)
        edge = (alpha > .15) & (alpha < .85)
        self.assertLess(float((c[edge][:, 1] - c[edge][:, 0]).mean()), .02)   # 绿不能比红多
        self.assertGreater(float((rgb[edge][:, 1] - rgb[edge][:, 0]).mean()), .1)

    def test_有颜色的底_半透明的毛不带底色_眼睛鼻子不受影响(self):
        for back in ((.27, .67, .35), (.28, .46, .75)):
            rgb, truth, plate = scene(back)
            y, x = np.mgrid[0:340, 0:340]
            r = np.hypot(y - 170, x - 170)
            ring = ((r > 60) & (r < 88)).astype(F) * .2                          # 身体外圈透出两成背景
            fur = np.array((.82, .76, .68), F)
            rgb = rgb + ring[..., None] * (plate - rgb)
            art = np.broadcast_to(fur, rgb.shape).copy()                         # 静息姿态的原图，知道眼睛鼻子在哪
            parts = {(.45, .66, .82): np.hypot(y - 150, x - 150) < 9, (.85, .45, .55): np.hypot(y - 190, x - 170) < 9}
            for tone, m in parts.items():
                rgb[m] = art[m] = tone
            st = matte.Settings()
            mask, s, _, _ = matte.rough(rgb, st)
            noise = matte.noise_level(rgb, ~grow(mask, 40))
            k = matte.cast(rgb, s, shrink(mask, 40))
            keep = matte.features(art, truth > .5, k)
            alpha, _, _ = matte.fur(rgb, s, noise, mask, st)
            better = matte.bound(alpha, rgb, s, k, keep)
            inside = (r > 64) & (r < 84)
            self.assertGreater(float(alpha[inside].mean()), .95)                 # 不约束时被当成实的
            self.assertLess(abs(float(better[inside].mean()) - .8), .07)
            color = matte.neutral(matte.foreground(rgb, plate, better, noise), better, k, keep)
            self.assertLess(np.abs(color[inside].mean(0) - fur * (color[inside].mean() / fur.mean())).max(), .03)
            for tone, m in parts.items():
                self.assertTrue((better[m] > .99).all() and np.abs(color[m] - tone).max() < .02, (back, tone))
        self.assertIsNone(matte.cast(rgb, np.full_like(rgb, .6), shrink(mask, 40)))   # 灰底没有色相可用

    def test_跨帧稳定只动看不清的毛边_变化大的地方不掺(self):
        rgb, truth, _ = scene((.59, .6, .605))
        rng = np.random.default_rng(1)
        shaky = [np.clip(truth + rng.normal(0, .08, truth.shape) * ((truth > .02) & (truth < .98)), 0, 1).astype(F) for _ in range(3)]
        unsure = np.full(truth.shape, .02, F)
        out, _ = temporal.steady(shaky[0], unsure, rgb, .004, [(shaky[1], rgb), (shaky[2], rgb)])
        edge = (truth > .1) & (truth < .9)
        self.assertLess(np.abs(out - truth)[edge].mean(), .8 * np.abs(shaky[0] - truth)[edge].mean())
        sure, _ = temporal.steady(shaky[0], np.zeros_like(truth), rgb, .004, [(shaky[1], rgb)])
        self.assertTrue(np.allclose(sure, shaky[0]))
        moved = rgb.copy()
        moved[:, 60:100] = .2                                                # 前一帧这里被挡住
        held, mix = temporal.steady(shaky[0], unsure, rgb, .004, [(np.zeros_like(truth), moved)])
        self.assertLess(float(mix[:, 66:94].max()), .02)


class Screen(Temp):
    """真实蓝幕才有的情况：墙脚的暗带、脚下的影子、与底色同色的眼睛、离身体很远的胡须。"""
    def frame(self, closed=0.0, drop=0.0):
        h, w = 300, 420
        y, x = np.mgrid[0:h, 0:w].astype(F) + .5
        band = 1 - .3 * np.exp(-((y - 190) / 25) ** 2) + .12 * (y > 215)
        back = np.array((.14, .42, .68), F) * band[..., None]
        back = back * (1 - .6 * np.exp(-((y - 252) / 9) ** 2) * np.clip((90 - np.abs(x - 210)) / 25, 0, 1))[..., None]
        r = np.hypot((x - 210) / 1.1, y - 165 - drop)
        a = np.clip((82 - r) / 2.5 + .5, 0, 1) * (y < 249)
        hair = np.exp(-((y - 130 - .1 * (x - 300)) / .8) ** 2) * (x > 285) * (x < 345) * .6
        rng = np.random.default_rng(4)
        fur = np.array((.84, .78, .7), F) * (1 + .05 * blur(rng.normal(0, 1, (h, w)).astype(F), 1.5) / .2)[..., None]
        eye = np.hypot(x - 180, y - 140 - drop) < 10 * (1 - closed) + .01
        fur[eye] = (.2, .45, .72)
        alpha = np.maximum(a, hair).astype(F)
        rgb = fur * alpha[..., None] + back * (1 - alpha[..., None]) + rng.normal(0, .003, (h, w, 3))
        return np.clip(rgb, 0, 1).astype(F), alpha, eye, hair > .4

    def test_暗带和影子都算背景_眼睛不动_胡须不断(self):
        rgb, truth, eye, whisker = self.frame()
        st = matte.scaled(matte.Settings(), 300 / 1080)
        ring = np.ones(rgb.shape[:2], bool)
        ring[12:-12, 12:-12] = False
        along = screen.hue(rgb, ring)
        mask, plate, sigma, _ = screen.by_hue(rgb, ring, along, st)
        self.assertGreater(float((mask & (truth > .5)).sum() / (mask | (truth > .5)).sum()), .95)
        sc = screen.scene(rgb, plate, mask, along, 20)
        alpha, _, p, solid = screen.fur(rgb, plate, max(sigma, .004), mask, sc, st)
        below = np.zeros_like(mask)
        below[254:] = True
        self.assertLess(float(alpha[below].mean()), .01)
        self.assertLess(float(np.abs(alpha - truth)[grow(mask, 3)].mean()), .05)
        column = (alpha * whisker)[:, 292:340].max(0)
        self.assertGreater(float(column.min()), .15, '胡须断了')
        c = screen.colour(rgb, p, alpha, solid, sc)
        self.assertTrue((alpha[eye] > .999).all() and np.abs(c[eye] - rgb[eye]).max() < 1e-6)
        t = (c - (c @ np.array([.299, .587, .114], F))[..., None]) @ along
        self.assertLess(float(t[(alpha > .3) & ~grow(eye, 2)].max()), .06)                  # 毛边不带蓝

    def test_时间轴_两段在闭眼时重叠(self):
        pts = np.arange(121) * 1000 / 24
        jobs = look.timeline(pts, [[0, 1083], [3125, 5000]], 16, 6)
        self.assertEqual(sum(len(j) == 3 for j in jobs), 6)
        self.assertEqual((jobs[0], jobs[-1]), ((0,), (120,)))
        k = [j[2] for j in jobs if len(j) == 3]
        self.assertTrue(k == sorted(k) and 0 < k[0] < .1 and .9 < k[-1] < 1)
        self.assertEqual(len(look.timeline(pts, [[0, 5000]], 16, 0)), 81)

    def test_对齐过渡_不出重影(self):
        a = np.dstack([self.frame()[0], self.frame()[1]])
        b = np.dstack([self.frame(drop=6)[0], self.frame(drop=6)[1]])
        for p in (a, b):
            p[..., :3] *= p[..., 3:]
        mid = look.blend(a, b, .5)
        want = self.frame(drop=3)[1]
        plain = .5 * (a + b)
        top = slice(60, 110)                                                                # 头顶：直接叠加会有两道边
        self.assertLess(float(np.abs(mid[top, 150:270, 3] - want[top, 150:270]).mean()), .6 * float(np.abs(plain[top, 150:270, 3] - want[top, 150:270]).mean()))

    def test_从蓝幕视频到新素材包(self):
        frames = [np.round(self.frame(closed=min(1, max(0, 1 - abs(n - 12) / 6)))[0] * 255).astype(np.uint8) for n in range(25)]
        media.encode(self.dir / 'v.mp4', frames, [1000 / 24] * 25, crf=12)
        cfg = look.settle(dict(video='v.mp4', view='front', action='blink', parts=[[0, 1000]], look=dict(name='试', crop=[10, 20, 400, 260], anchor=dict(x=200, y=229), bodyHeight=166)), self.dir)
        r = look.convert(cfg, self.dir / 'out')
        self.assertLess(r['camera']['checked_px'], .3)
        p = look.pack(self.dir / 'out', self.dir / 'pack')
        m = pack.read_json(self.dir / 'pack/pet.json')
        self.assertEqual((p['frames'], len(m['actions']['blink']['frames']), m['actions']['blink']['next']), (18, 17, 'idle'))
        self.assertEqual((self.dir / 'pack/idle/000.png').read_bytes(), (self.dir / 'pack/blink/000.png').read_bytes())
        b = qa.blind([qa.read(f) for f in sorted((self.dir / 'out/aligned').glob('*.png'))], qa.read(self.dir / 'out/rest.png'), m['anchor'])
        self.assertEqual((b['empty'], b['leaks'], b['ground_px']), ([], 0, 0.0))


class Video(Temp):
    def test_变帧率和旋转_一帧不多一帧不少(self):
        rng = np.random.default_rng(0)
        base = np.zeros((90, 160, 3), np.uint8)
        base[20:60, 30:90] = (200, 60, 40)
        frames = [np.roll(base, 7 * i, 1) for i in range(7)]
        gaps = [33.3, 41.7, 16.7, 50, 33.3, 25, 40]
        p = media.encode(self.dir / 'a.mp4', frames, gaps, lossless=True)
        info = media.probe(p)
        self.assertTrue(info['variable_rate'])
        self.assertTrue(np.allclose(info['pts_ms'], np.cumsum([0] + gaps[:-1]), atol=.1), info['pts_ms'])
        got = dict(media.decode(p, info))
        self.assertEqual(list(got), list(range(7)))
        for i, f in enumerate(frames):
            self.assertLess(np.abs(got[i] * 255 - f).max(), .01)
        media.run(['ffmpeg', '-v', 'error', '-y', '-display_rotation', '90', '-i', p, '-c', 'copy', self.dir / 'b.mp4'])
        media.run(['ffmpeg', '-v', 'error', '-y', '-i', self.dir / 'b.mp4', '-frames:v', '1', self.dir / 'b.png'])
        turned = next(media.decode(self.dir / 'b.mp4'))[1]
        want = np.asarray(Image.open(self.dir / 'b.png').convert('RGB'))
        self.assertEqual(turned.shape, want.shape)
        self.assertLess(np.abs(turned * 255 - want).mean(), 1)
        del rng


class Pack(Temp):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp())
        cls.base = cls.home / 'baseline'
        restore.restore(cls.base)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, True)

    def result(self, action='blink', view='front', change=None):
        m = pack.read_json(self.base / view / 'pet.json')
        out = self.dir / f'r{len(list(self.dir.iterdir()))}'
        (out / 'aligned').mkdir(parents=True)
        frames = m['actions'][action]['frames']
        for i, f in enumerate(frames):
            a = np.asarray(Image.open(self.base / view / f['file'])).copy()
            Image.fromarray(change(a) if change else a).save(out / 'aligned' / f'{i:04}.png')
        (out / 'report.json').write_text(json.dumps(dict(view=view, action=action, durations=canvas.fps_durations(len(frames)))))
        return out

    def test_只换一个动作_其余874张和清单字段不变(self):
        r = pack.build(self.result(), self.base, self.dir / 'p')
        self.assertEqual((r['views'], r['turns'], r['png'], r['added']), (['back', 'front', 'left', 'right'], 8, 874 + 13, 13))
        old, new = (pack.read_json(p / 'front/pet.json')['actions']['blink'] for p in (self.base, self.dir / 'p'))
        self.assertEqual({k: v for k, v in old.items() if k != 'frames'}, {k: v for k, v in new.items() if k != 'frames'})
        self.assertEqual([f['ms'] for f in new['frames'][:4]], [62, 63, 62, 63])
        pack.solo(self.dir / 'p', 'front', self.dir / 'solo')
        solo = pack.read_json(self.dir / 'solo/pet.json')
        self.assertTrue('turns' not in solo and {'idle', 'blink'} <= set(solo['actions']))

    def test_走路类动作不许只换图_首尾对不上也不放行(self):
        with self.assertRaisesRegex(SystemExit, 'forward'):
            pack.build(self.result('walk', 'left'), self.base, self.dir / 'p1')
        def lift(a):
            return np.roll(a, -6, 0)
        with self.assertRaisesRegex(SystemExit, '重选入点'):
            pack.build(self.result(change=lift), self.base, self.dir / 'p2')
        self.assertFalse((self.dir / 'p2').exists())

    def test_查得出空帧_越界_漂移_残留颜色(self):
        m = pack.read_json(self.base / 'front/pet.json')
        a = np.asarray(Image.open(self.base / 'front' / m['actions']['idle']['frames'][0]['file'])).copy()
        good = qa.blind([a] * 4, a, m['anchor'])
        self.assertTrue(all(v['ok'] for v in qa.judge(good, qa.LIMITS).values()), good)
        side, dirty = np.roll(a, 3, 1), a.copy()
        dirty[0:4, 0:4, :3] = 90
        edge = a.copy()
        edge[-1, 200] = 255
        r = qa.blind([a, side, np.zeros_like(a) + (a * [0, 0, 0, 0]).astype(np.uint8), dirty, edge][:2] + [dirty, edge], a, m['anchor'])
        bad = {k for k, v in qa.judge(r, qa.LIMITS).items() if not v['ok']}
        self.assertTrue({'foot_px', 'leaks', 'clipped'} <= bad, (bad, r))
        green, dull = a.copy(), a.copy()
        thin = (a[..., 3] > 30) & grow(a[..., 3] < 5, 8)
        green[thin, 1] = np.minimum(green[thin, 1].astype(int) + 25, 255)            # 毛边整圈发绿
        dull[..., :3] = a[..., :3].mean(2, keepdims=True)                            # 眼睛鼻子没了颜色
        dull[a[..., 3] == 0] = 0
        back = (.27, .67, .35)
        self.assertTrue(all(v['ok'] for v in qa.judge(qa.blind([a] * 3, a, m['anchor'], back), qa.LIMITS).values()))
        self.assertFalse(qa.judge(qa.blind([green] * 3, a, m['anchor'], back), qa.LIMITS)['tint']['ok'])
        patch = a.copy()                                                             # 只有脚边一小块补成了品红，平均看不出来
        y = np.nonzero((a[..., 3] > 250).sum(1) > 60)[0][-1]
        patch[y - 4:y, 180:188] = (190, 90, 130, 255)
        spot = qa.judge(qa.blind([a, patch, a], a, m['anchor'], back), qa.LIMITS)
        self.assertTrue(spot['tint']['ok'] and not spot['tint_spot']['ok'], spot)
        self.assertFalse(qa.judge(qa.blind([dull] * 3, a, m['anchor'], back), qa.LIMITS)['feature']['ok'])


class Whole(Temp):
    """从视频到四向包。960×540，只有推荐分辨率的一半，为的是跑得快。"""
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp())
        cls.base = cls.home / 'baseline'
        restore.restore(cls.base)
        cls.place = canvas.Place(1.9, 72.4, -8.6)
        synth.make(cls.base, 'front', 'blink', cls.home / 's', 'gray', size=(960, 540), place=cls.place)
        shutil.move(cls.home / 's/truth', cls.home / 'hidden')            # 转换时读不到真值
        cls.cfg = {**pipeline.DEFAULTS, 'video': str(cls.home / 's/clip.mp4'), 'pack': str(cls.base), 'view': 'front', 'action': 'blink'}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, True)

    def test_转换_检查_打包(self):
        r = pipeline.convert(self.cfg, self.dir / 'out')
        self.assertAlmostEqual(r['place']['scale'], self.place.scale, 2)
        self.assertLess(abs(r['place']['left'] - self.place.left) + abs(r['place']['top'] - self.place.top), .3)
        o = check(self.dir / 'out', self.base, self.home / 'hidden')
        limits = {**qa.LIMITS, **qa.TRUTH_LIMITS, 'back_diff': 7.0, 'shake_vs_truth': 6.0, 'feature': 4.0}   # 分辨率减半，这三项达不到正式上限（实测 6.1、5.1、3.1），只防退步
        self.assertEqual([k for k, v in (o['checks'] | o['truth']).items() if k in limits and not qa.judge({k: v}, limits)[k]['ok']], [], o['verdict'])
        self.assertTrue((self.dir / 'out/closeups.png').is_file() and (self.dir / 'out/compare.mp4').is_file())
        self.assertEqual(pack.build(self.dir / 'out', self.base, self.dir / 'pack')['turns'], 8)
        with self.assertRaises(SystemExit):
            pipeline.convert(self.cfg, self.dir / 'out')                      # 不覆盖旧结果

    def test_换用外部抠像程序(self):
        script = self.dir / 'm.py'
        script.write_text("""
import sys, numpy as np
from pathlib import Path
from PIL import Image
for f in Path(sys.argv[1]).glob('*.png'):
    a = np.asarray(Image.open(f).convert('RGB')).astype(float)
    d = np.abs(a - (150, 152, 154)).max(2)
    Image.fromarray(np.clip((d - 8) * 12, 0, 255).astype(np.uint8)).save(Path(sys.argv[2]) / f.name)
""", encoding='utf-8')
        r = pipeline.convert({**self.cfg, 'matte': dict(name='示例', command=[sys.executable, str(script), '{frames}', '{alpha}'])}, self.dir / 'out')
        self.assertEqual(r['method'], dict(external='示例'))
        self.assertEqual(len(list((self.dir / 'out/aligned').glob('*.png'))), len(r['picks']))
        script.write_text('')
        with self.assertRaisesRegex(SystemExit, '少了'):
            pipeline.convert({**self.cfg, 'matte': dict(command=[sys.executable, str(script), '{frames}', '{alpha}'])}, self.dir / 'out2')


if __name__ == '__main__':
    unittest.main()
