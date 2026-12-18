import csv
from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk
from modules.config import UI
from modules.vehicles import DATA, CONFIG, OUTPUT, TYPES


@lru_cache(maxsize=1)
def records():
    items = {}
    with (OUTPUT / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file):
            key = int(record["annotation"])
            frame = int(record["image_id"])
            rect = tuple(int(record[k]) for k in ("left","top","right","bottom"))
            label = record["truth"]
            info, answers = items.setdefault(key, ((frame,rect,label), {}))
            name = record["model"]
            index = int(record["index"])
            kind = TYPES[index] if index in TYPES else "other"
            if info != (frame,rect,label) or name in answers or kind != record["prediction"]:
                raise ValueError(key)
            answers[name] = (name,record["imagenet"],f"{float(record['score']):.1%}",UI[kind],UI[label])
    if len(items) != 2982 or any(set(a) != set(CONFIG["models"]) for _,a in items.values()):
        raise ValueError("Incomplete COCO results")
    return sorted(items.items(), key=lambda item:(item[1][0][0],item[0]))


#функция выделения объекта на кадре COCO и подготовки вырезки для просмотра
def frame(group, position, requested):
    items = [(key,info,answers) for key,(info,answers) in records() if group=="all" or group==info[2]]
    if requested is not None:
        position = next((i for i,(_,info,_) in enumerate(items) if info[0]==requested), None)
        if position is None:
            raise ValueError(UI["noid"])
    position %= len(items)
    key, (image_id,rect,label), answers = items[position]
    with Image.open(DATA / f"{image_id:012d}.jpg") as source:
        image = source.convert("RGB")
    crop = image.crop(rect)
    x,y,r,b = rect
    ImageDraw.Draw(image).rectangle((x,y,r-1,b-1),outline="#ffcc22",width=2)
    return [image,crop], [answers[m] for m in CONFIG["models"]], image_id,key,position,len(items)


def draw(canvas, images):
    canvas.delete("all")
    canvas.photos = []
    width, height = canvas.winfo_width(), canvas.winfo_height()
    if width < 100 or height < 90:
        return
    split = int(width*.62)
    for image,x,space,caption in zip(images,[0,split],[split,width-split],UI["vehicleviews"],strict=True):
        scale = min((space-18)/image.width,(height-52)/image.height)
        size = tuple(max(1,round(n*scale)) for n in image.size)
        picture = ImageTk.PhotoImage(image.resize(size,Image.Resampling.BILINEAR))
        canvas.photos.append(picture)
        canvas.create_text(x+space//2,20,text=caption,fill="white",font=("Segoe UI",11,"bold"))
        canvas.create_image(x+space//2,(height+38)//2,image=picture)

