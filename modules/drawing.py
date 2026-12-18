from PIL import ImageDraw, ImageTk, ImageFont

COLORS = {"car": "#21ff83", "truck": "#ff5147", "bus": "#449eff", "motorcycle": "#ffe255"}


#функция вывода подписей к рамкам объектов
def draw_labels(image, tags):
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    height = 18
    lanes = {y: [(0, image.width)] for y in range(0, image.height-height+1, height+2)}
    boxes = []
    labels = []
    for x, y, text, color in tags:
        width = font.getbbox(text)[2]+6
        spots = []
        for top, spaces in lanes.items():
            for start, end in spaces:
                if end-start >= width:
                    left = max(start, min(round(x), end-width))
                    distance = (left-x)**2 + (top+height-y)**2
                    spots.append((distance, top, left, start, end))
        if not spots:
            continue
        _, top, left, start, end = min(spots)
        right, bottom = left+width, top+height
        lanes[top].remove((start, end))
        if start < left-2:
            lanes[top].append((start, left-2))
        if right+2 < end:
            lanes[top].append((right+2, end))
        pen.line((x, y, max(left, min(x, right-1)), max(top, min(y, bottom-1))), fill=color, width=1)
        boxes.append((left, top, right, bottom))
        labels.append((text, color))
    for (left, top, right, bottom), (text, color) in zip(boxes, labels, strict=True):
        pen.rectangle((left, top, right-1, bottom-1), fill=color)
        pen.text((left+3, top), text, fill="black", font=font)
    return boxes


def draw_panels(grid, source, views, panels, selection, original_title):
    grid.delete("all")
    grid.photos = []
    columns = 2 if len(views) > 1 else 1
    rows = (len(views) + columns - 1) // columns
    cell_w = grid.winfo_width() // columns
    cell_h = grid.winfo_height() // rows
    if cell_w < 50 or cell_h < 70:
        return
    for i, name in enumerate(views):
        width, height = cell_w-8, cell_h-30
        image = source.copy()
        image.thumbnail((width, height))
        scale = image.width / source.width
        draw = ImageDraw.Draw(image)
        objects = panels.get(name, [])
        tags = []
        for number, obj in enumerate(objects, 1):
            box = [round(x*scale) for x in obj["box"]]
            color = COLORS[obj["kind"]]
            selected = selection == (name, number)
            if selected:
                draw.rectangle(box, outline="white", width=6)
            draw.rectangle(box, outline=color, width=2)
            tags.append((box[0], box[1], str(number), color))
        shown = len(draw_labels(image, tags))
        caption = original_title if name is None else name
        if name in panels:
            caption += f"  ·  {len(objects)}"
            if shown < len(tags):
                caption += f"  [{shown}/{len(tags)}]"
        rendered = ImageTk.PhotoImage(image)
        grid.photos.append(rendered)
        x = (i%columns)*cell_w + cell_w // 2
        y = (i // columns)*cell_h
        grid.create_image(x, y+height // 2+2, image=rendered)
        grid.create_text(x, y+cell_h-14, text=caption, fill="white", font=("Segoe UI", 10))
