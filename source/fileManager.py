from ast import For

from PIL import Image
import os

import fitz  # PyMuPDF
import io
def multi_page_tif_to_pdf(tif_path, pdf_path):
    """Convert multi-page tif to PDF"""
    image = Image.open(tif_path)
    
    # Convert to RGB if needed
    if image.mode in ('RGBA', 'LA', 'P'):
        image = image.convert('RGB')
    else:
        image = image.convert('RGB')
    
    # Extract all frames for multi-page tif
    frames = []
    try:
        while True:
            frame = image.copy().convert('RGB')
            frames.append(frame)
            image.seek(image.tell() + 1)
    except EOFError:
        pass
    
    # Save as PDF
    if frames:
        frames[0].save(pdf_path, save_all=True, append_images=frames[1:])
    print(f"Converted {tif_path} to {pdf_path}")






def pdf_to_images_fitz(pdf_path, output_folder, file_name, zoom=2):
    """Convert PDF to images using PyMuPDF (faster)"""
    pdf = fitz.open(pdf_path)
    
    for page_num in range(len(pdf)):
        page = pdf[page_num]
        # Render page to image (zoom factor for quality)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        
        # Save image
        output_path = f"{output_folder}/{os.path.splitext(file_name)[0]}_page_{page_num+1}.png"
        pix.save(output_path)
        print(f"Saved {output_path}")
    
    pdf.close()

# Usage
input_folder = "C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\pdf_signatures"
output_folder = "C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\image_signatures"
for file in os.listdir(input_folder):
    if file.endswith(".pdf"):   
        pdf_path = os.path.join(input_folder, file)
        pdf_to_images_fitz(pdf_path, output_folder, file, zoom=2)
        # break
# pdf_to_images_fitz('input.pdf', output_folder, zoom=2)


# Usage

# folder = "C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\tiff_images"
# output_folder = "C:\\Users\\mkman\\OneDrive\\Documents\\Deepa_tech\\Signatrure_images\\pdf_signatures"


# file_list = ["38.tif", "39.tif", "40.tif", "41.tif", "42.tif", "43.tif", "44.tif", "45.tif", "46.tif", "47.tif", "48.tif", "49.tif", "50.tif","51.tif","52.tif","53.tif","54.tif","55.tif","56.tif"]
# for file in file_list:
#     if file.endswith(".tif") or file.endswith(".tif"):
#         tif_path = os.path.join(folder, file)
#         pdf_path = os.path.join(output_folder, os.path.splitext(file)[0] + ".pdf")
#         multi_page_tif_to_pdf(tif_path, pdf_path)
#         # break

# multi_page_tif_to_pdf('input.tif', 'output.pdf')