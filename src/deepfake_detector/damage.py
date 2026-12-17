import subprocess

import cv2


def damage_video(source, target, crf=30, side=480):
    """Save a copy like one sent over WhatsApp: shrunk to 480p and compressed hard."""
    # sets the shorter side, never enlarged; H.264 needs even sizes
    short = f"trunc(min({side},min(iw,ih))/2)*2"
    scale = f"scale='if(lt(iw,ih),{short},-2)':'if(lt(iw,ih),-2,{short})'"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-vf", scale]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "copy", str(target)]
    subprocess.run(cmd, check=True)


def damage_image(image, quality=75):
    """The photo as it looks after sending: longer side at most 1600 px, saved again as JPEG."""
    height, width = image.shape[:2]
    scale = min(1, 1600 / max(height, width))
    if scale < 1:
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
