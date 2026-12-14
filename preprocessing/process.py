import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# so this is our stage 03 and we have the data (stage 02/01) and all
# we need to scan, not exactly tht bcs v dont use ocr so we read it and i dentitfy whre the darkness [(ink) --> ppr is bright] is.

# we use cv2 for reading the png files bcs both np and pd dont read these extension

# merges the results into one
# images.npy + metadata.csv and pages that fail the safety check go to bad_pages.csv instead of crashing

PAGE = None   # page name -> reads PAGE.png and PAGE.txt  (writer name is taken from it too)
# None -> process ALL pages in raw_data.   
# "sample" -> only sample.png / sample.txt (use with SHOW_WINDOWS = True to look at the steps)
INK = "dark"       # "auto", "colour" (blue/red/green pens) or "dark" (black pen, pencil)
MIN_AREA = 40     # shapes smaller than this are dust
SHOW_WINDOWS = False     # False -> skips the popups
# eep SHOW_WINDOWS False when looping over all pages, or a popup opens for every page
dataDir = Path(__file__).resolve().parent.parent / "data" 


def show(name, image):
    # photo is huge, so shrink the window
    if not SHOW_WINDOWS:
        return
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)   # creates a window that you're allowed to resize
    cv2.resizeWindow(name, 900, 650)  # resize
    cv2.imshow(name, image)
    cv2.waitKey(0)   # wait until a key pressed
    cv2.destroyAllWindows()


def merge_parts(boxes):
    # join boxes that sit above/below each other: they are pieces of one character
    boxes = list(boxes)
    limit = 0.35 * np.percentile([h for x, y, w, h in boxes], 75)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes[i], boxes[j]
                overlap = min(x1 + w1, x2 + w2) - max(x1, x2)
                gap = max(y1, y2) - min(y1 + h1, y2 + h2)
                if overlap > 0.5 * min(w1, w2) and gap <= limit:
                    x, y = min(x1, x2), min(y1, y2)
                    boxes[i] = (x, y, max(x1 + w1, x2 + w2) - x, max(y1 + h1, y2 + h2) - y)
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


TALL_MARKS = "!?()[]{}/\\&%$#@"    # tall punctuation: it shows up as a shape, so count it and throw it away later


def straighten(colour):
    # a tilted photo makes the ruled lines slanted, and then the horizontal line remover misses them
    grey = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 30, 100)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 720, 100, minLineLength=colour.shape[1] // 5, maxLineGap=20)
    if segments is None:
        return colour
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in segments.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) < 10]
    if not angles or abs(np.median(angles)) < 0.2:
        return colour
    h, w = colour.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(np.median(angles)), 1.0)
    return cv2.warpAffine(colour, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_image(page, inDir="raw_data"):
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        path = dataDir / inDir / f"{page}{ext}"
        if path.exists():
            return path
    return dataDir / inDir / f"{page}.png"


def process_page(page, debugDir, inDir="raw_data"):
    # returns (images, table) for one page, or raises ValueError / FileNotFoundError if the page is bad
    writer = page.split("_")[0]    # sara_1 -> sara

    # imread loads it as a numpy array (no extra conversion needed)
    colour = cv2.imread(str(find_image(page, inDir)))   # colour (BGR) because blue ink vs grey lines needs the colour

    if colour is None:
        raise FileNotFoundError("Could not read the image, check the path")

    # checking -> img health
    print(colour.shape)   # (height, width, 3)   -> when we know photo size we can decide how much to shrink
    print(colour.dtype)     # confirms the pixel values are 0-255 so dividing by 255 later gives values from 0 to 1
    print(colour.min(), colour.max())

    # min/max show whether the photo has good contrast.
    # min around 0-60 and max around 200-255: ink is dark and paper is bright, which is good.
    # min 120 and max 180: a flat, gray photo. The ink and paper are hard to separate, so thresholding may fail.
    # max stuck at 100: the photo is too dark (bad lighting).
    # If all pixels are the same (min == max), the image is blank or damaged.

    # shrink huge phone photos so strokes/noise are a sensible size
    if colour.shape[1] > 1600:
        scale = 1600 / colour.shape[1]
        colour = cv2.resize(colour, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    colour = straighten(colour)

    # now thresholding
    # we do cleaning ---> ink / no ink per pixel so we can find the shape

    # the ruled lines on the paper are grey and our pen is blue -> blue ink has a big (blue - red) value
    # paper, shadows and grey lines have blue - red ~ 0, so they vanish by themselves (no line removal needed)
    # coloured ink has a big gap between its strongest and weakest channel. grey lines, shadows and paper do not
    chroma = (colour.max(axis=2).astype(np.int16) - colour.min(axis=2)).astype(np.uint8)
    chroma = cv2.GaussianBlur(chroma, (3, 3), 0)
    paper = float(np.median(chroma))     # tinted paper / warm light
    chroma = np.clip(chroma - paper, 0, 255).astype(np.uint8)
    ink = INK
    if ink == "auto":
        ink = "colour" if np.percentile(chroma, 99) > 40 else "dark"
    print("ink mode:", ink)
    if ink == "colour":
        T, binary = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # dark pens: darkness compared to the local paper brightness, then thin long lines are removed
        img = cv2.GaussianBlur(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        binary = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
        lineLength = max(40, binary.shape[1] // 10)
        horizontalKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (lineLength, 1))
        ruledLines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontalKernel)
        binary = cv2.subtract(binary, ruledLines)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))

    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))   # removes tiny specks
    print("unique values:", np.unique(binary))       # should be [0 255]
    print("ink pixels:", (binary == 255).sum(), "of", binary.size)  # sum where the pixel is ink -> no. of ink pixels and size give total num of pixels
    show("binary", binary)


    # now we find the shapes
    # Contour detection groups touching white pixels into separate shapes and gives each one a box
    # idea: outline around a connected white blob -> each boundary is a contour -> each contour gives bounding box (x, y, w, h)
    # x, y : top - left corner of box
    # w, h : width - height

    # _ ignore sec val v donot require
    # findContours returns a list of outlines
    # retr_extrenal : only the outer outline
    # CHAIN_APPROX_SIMPLE stores only the corner points of each outline instead of every pixel, which saves memory

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # doesnt return shapes in reading order  (maybe bottom-to-top or right-to-left)
    print("raw shapes found:", len(contours))   # gives count

    # go through every boundary, keep only real shapes, ignore tiny specks of dust that would otherwise count as one giant shape <--- list comp.
    # cv2.boundingRect(c) turns an outline into the box
    # areas of every shape, smallest to biggest -> noise is the small numbers, put MIN_AREA at the jump
    allBoxes = [(cv2.boundingRect(c), cv2.contourArea(c)) for c in contours]
    print(sorted(int(a) for _, a in allBoxes))

    # NOTE (added): the size test now uses the BOX area (w*h) and not contourArea. A thin "1" or "I" drawn as a
    # near-vertical line has almost no contour area, so it was being thrown away as dust.
    boxes = [bx for bx, a in allBoxes if MIN_AREA <= bx[2] * bx[3] <= 0.10 * binary.size]

    if not boxes:
        raise ValueError("no shapes found")

    boxes = merge_parts(boxes)    # i/j dots, the loose top bar of a 5, broken strokes

    # full stop / dots of i and j are much shorter than letters -> drop them (limitation from proposal: i, j dots)
    medianH = np.median([h for (x, y, w, h) in boxes])
    boxes = [bx for bx in boxes if bx[3] >= 0.4 * medianH]
    print("shapes after removing noise:", len(boxes))

    # draw on a colour copy of the photo so we can check by eye (yellow = raw shape, red = final box)
    shown = colour.copy()
    for (x, y, w, h), colourBGR in [(bx, (0, 255, 255)) for bx, a in allBoxes] + [(bx, (0, 0, 255)) for bx in boxes]:
        cv2.rectangle(shown, (x, y), (x + w, y + h), colourBGR, 1)
    cv2.imwrite(str(debugDir / f"{page}_boxes.png"), shown)
    show("boxes", shown)


    # put the boxes in reading order
    # The idea:
    # Group the boxes into lines, using their height on the page
    # Inside each line, sort left to right
    # Put the lines top to bottom.   (compare against the line's average height and not be y and x)

    # the typed text (labels)
    textPath = dataDir / inDir / f"{page}.txt"

    text = "".join(c for c in textPath.read_text(encoding="utf-8").upper() if c.isascii() and (c.isalnum() or c in TALL_MARKS))  # letters, digits, tall marks
    print("shapes:", len(boxes), "| characters in text:", len(text))  # total shapes (boxes) and text

    if len(boxes) != len(text):
        raise ValueError(f"{len(boxes)} shapes but {len(text)} characters")

    # sort into reading order  (left to right, then top to bottom)
    typicalCHarHeight = np.median([h for (x, y, w, h) in boxes])     # a typical character height
    boxes.sort(key=lambda bx: bx[1] + bx[3] / 2)    # sort by vertical centre

    lines, current = [], [boxes[0]]
    for bx in boxes[1:]:
        lineCentre = np.mean([k[1] + k[3] / 2 for k in current])

        # NOTE (added): tolerance raised from 0.5 to 1.0 x character height. With 0.5, letters that hang below the line
        # (q, j, y, g, p) or float above it were cut off into their OWN line, so they were put in the wrong reading
        # order and got the wrong label even when the shape count matched. Real text lines are much further apart than 1.0.
        if abs((bx[1] + bx[3] / 2) - lineCentre) > typicalCHarHeight * 1.0:
            lines.append(current)     # big jump down = new line
            current = [bx]
        else:
            current.append(bx)     # same line

    lines.append(current)

    boxes = [bx for line in lines for bx in sorted(line, key=lambda bx: bx[0])]   # left to right in each line

    # show the order on the pic
    shown = colour.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(shown, str(i), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.imwrite(str(debugDir / f"{page}_order.png"), shown)     # NOTE (added): check this image for every page
    show("order", shown)


    # tall marks have done their job (keeping the order right), now drop them
    keep = [i for i, c in enumerate(text) if c.isalnum()]
    boxes = [boxes[i] for i in keep]
    text = "".join(text[i] for i in keep)

    # now cropping each box to 28x28, attaching the label, saving

    # crop each box -> 28x28 (MNIST style: white char on black, centred)
    # MNIST is a famous, ready-made dataset of handwritten digits (0 to 9)
    # It is the "hello world" of machine learning, and almost everyone tests their first neural network on it
    # we using this for testing and for generalization (our stage 5)

    images = []
    for (x, y, w, h) in boxes:
        crop = binary[y:y + h, x:x + w]
        # thin pens almost vanish when shrunk, so thicken them to about 2.5 px at the final size (MNIST-like)
        stroke = 4 * float(cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, 3)[1:-1, 1:-1][crop > 0].mean()) if crop.any() else 0
        grow = int(round(2.5 * max(w, h) / 20.0 - stroke))
        if grow > 0:
            crop = cv2.dilate(np.pad(crop, grow), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow + 1, grow + 1)))
            ys, xs = np.nonzero(crop)
            crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            h, w = crop.shape
        scale = 20.0 / max(w, h)      # longest side becomes 20 px, keeps proportions
        newW, newH = max(1, round(w * scale)), max(1, round(h * scale))
        crop = cv2.resize(crop, (newW, newH), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), dtype=np.uint8)  # black 28x28 canvas
        top, left = (28 - newH) // 2, (28 - newW) // 2
        canvas[top:top + newH, left:left + newW] = crop   # paste in the centre

        # MNIST centres each digit by its centre of mass (the average position of the ink),
        # not by its bounding box. We shift the image so the centre of mass lands on the middle (14, 14),
        # so our images look like MNIST and the generalization gap is not inflated by a centring difference.
        m = cv2.moments(canvas)
        if m["m00"] > 0:
            shiftX, shiftY = round(14 - m["m10"] / m["m00"]), round(14 - m["m01"] / m["m00"])
            canvas = cv2.warpAffine(canvas, np.float32([[1, 0, shiftX], [0, 1, shiftY]]), (28, 28))

        canvas = canvas.astype(np.float32)
        images.append(canvas / max(canvas.max(), 1.0))    # faint ink still reaches full brightness

    images = np.array(images)
    print("images shape:", images.shape)    # (number of characters, 28, 28)

    # table: one row per image, same order as the images
    table = pd.DataFrame({"writer": writer, "page": page, "position": range(len(text)), "label": list(text)})

    if SHOW_WINDOWS:
        fig, axes = plt.subplots(1, 10, figsize=(15, 2))
        for ax, im, lab in zip(axes, images[:10], text[:10]):
            ax.imshow(im, cmap="gray")
            ax.set_title(lab)
            ax.axis("off")
        plt.show()

    return images, table


if __name__ == "__main__":
    # python process.py        -> data/raw_data  -> data/processed
    # python process.py test   -> data/test      -> data/processed_test
    testRun = sys.argv[1:] == ["test"]
    inDir = "test" if testRun else "raw_data"
    outDir = dataDir / ("processed_test" if testRun else "processed")
    debugDir = outDir / "debug"
    debugDir.mkdir(parents=True, exist_ok=True)

    # which pages to run
    if PAGE is None:
        pages = sorted({p.stem for p in (dataDir / inDir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")})
    else:
        pages = [PAGE]
    print("pages to process:", pages)

    allImages, allTables, badPages = [], [], []
    for page in pages:
        print("\n=====", page, "=====")
        done, firstError = False, None
        for mode in ["auto", "dark", "colour"]:
            INK = mode
            try:
                images, table = process_page(page, debugDir, inDir)
                allImages.append(images)
                allTables.append(table)
                print("GOOD PAGE:", page, "-> ink mode", mode)
                done = True
                break
            except (ValueError, FileNotFoundError) as e:
                firstError = firstError or str(e)
        if not done:
            print("BAD PAGE:", page, "->", firstError)
            badPages.append({"page": page, "reason": firstError})

    # each page gets its own files so running another page doesnt erase the previous one
    # all pages are merged, so nothing gets erased:
    # everything is merged into ONE images.npy and ONE metadata.csv, row i of the table = image i
    if allImages:
        np.save(outDir / "images.npy", np.concatenate(allImages))
        pd.concat(allTables, ignore_index=True).to_csv(outDir / "metadata.csv", index=False)
    else:   # nothing passed: remove old results so training cannot silently use them
        (outDir / "images.npy").unlink(missing_ok=True)
        (outDir / "metadata.csv").unlink(missing_ok=True)
    pd.DataFrame(badPages, columns=["page", "reason"]).to_csv(outDir / "bad_pages.csv", index=False)
    print(f"\ndone: {len(allImages)} good pages, {len(badPages)} bad pages")

# cursive being treated as a single box is the limitation from proposal