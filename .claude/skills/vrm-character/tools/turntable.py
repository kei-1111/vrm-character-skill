"""回るモデルの動画(mp4)か GIF を作る。ffmpeg が無ければ GIF になる。

  python -I turntable.py 設定.json 出力.mp4 [--model モデル] [--seconds 8] [--head]"""
import os, sys, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力'), ('--model', None, 'モデル'), ('--seconds', 8., '1周の秒数'), ('--head', False, '頭の大写し'), ('--pose', 'down', '姿勢'), ('--height', 720, '高さ(画素)'))
    m = C.model(q.model); _, H = m.height(); L = C.d.get('look', {}); h = L.get('head_size', H * .30) if q.head else H * 1.06; cy = L.get('head_center', H * .87) if q.head else H / 2; w = h * (1. if q.head else .56); gif = q.out.endswith('.gif') or not shutil.which('ffmpeg'); fps = 12 if gif else 24; n = int(q.seconds * fps); px = q.height / h; W_, H_ = int(w * px) // 2 * 2, int(h * px) // 2 * 2
    F = [m.draw(-360 * i / n, 0, 0, cy, W_ / px, H_ / px, px, pose=q.pose, aa=2, outline=True, light=(-.3, .6, .75), follow=True, bg=tuple(C.bg[::-1])) for i in range(n)]; os.makedirs(os.path.dirname(os.path.abspath(q.out)), exist_ok=True)
    if gif:
        from PIL import Image
        o = os.path.splitext(q.out)[0] + '.gif'; f = [Image.fromarray(a[..., ::-1]).quantize(128) for a in F]; f[0].save(o, save_all=True, append_images=f[1:], duration=int(1000 / fps), loop=0)
    else:
        o = q.out; p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W_}x{H_}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', o], stdin=subprocess.PIPE); [p.stdin.write(a.tobytes()) for a in F]; p.stdin.close(); p.wait()
    print('→', o)
