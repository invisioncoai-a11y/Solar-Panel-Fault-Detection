"""Create a contact sheet from the completed scientific figures, without changing them."""
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_4_implementation'
PLOTS=ROOT/'dataset/processed/preprocessing/clean_19972/noise_reduction_comparison/visualizations'
paths=sorted(PLOTS.glob('*.png'));assert len(paths)==16
width,height=480,350
sheet=Image.new('RGB',(width*4,height*4),'white');draw=ImageDraw.Draw(sheet)
for i,path in enumerate(paths):
    with Image.open(path) as im:thumb=ImageOps.contain(im.convert('RGB'),(width-12,height-30))
    x=(i%4)*width;y=(i//4)*height
    sheet.paste(thumb,(x+(width-thumb.width)//2,y+26))
    draw.text((x+5,y+5),path.name,fill='black')
sheet.save(OUT/'figure_contact_sheet.png')
print('Created contact sheet for all 16 completed figures.')
