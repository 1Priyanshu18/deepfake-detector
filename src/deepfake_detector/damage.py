import subprocess

# shorter side to 480, never enlarged; H.264 needs even sizes
SIDE = "trunc(min(480,min(iw,ih))/2)*2"
SCALE = f"scale='if(lt(iw,ih),{SIDE},-2)':'if(lt(iw,ih),-2,{SIDE})'"


def damage_video(source, target, crf=30):
    """Save a copy like one sent over WhatsApp: shrunk to 480p and compressed hard."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-vf", SCALE]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "copy", str(target)]
    subprocess.run(cmd, check=True)
