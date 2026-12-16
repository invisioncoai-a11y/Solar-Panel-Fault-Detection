"""Make a scientific-figure contact sheet for inspection; never edits production figures."""
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_3_implementation'
paths=sorted((ROOT/'dataset/processed/preprocessing/clean_19972/contrast_enhancement_comparison/visualizations').glob('*.png'))
assert len(paths)==14
width,height=460,340
sheet=Image.new('RGB',(width*4,height*4),'white');draw=ImageDraw.Draw(sheet)
for index,path in enumerate(paths):
    with Image.open(path) as image:
        thumb=image.convert('RGB');thumb.thumbnail((width-14,height-42))
        x=(index%4)*width;y=(index//4)*height
        sheet.paste(thumb,(x+(width-thumb.width)//2,y+32))
        draw.text((x+7,y+6),path.name[:60],fill='black')
sheet.save(OUT/'figure_contact_sheet.png')
print('Created contact sheet for',len(paths),'training-only scientific figures.')
