from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle
from PIL import Image
import requests
from contextlib import contextmanager
import copy
import tempfile
from pathlib import Path
import os 
import torch
import numpy as np 
from arrgh import arrgh
import sys
from collections import Counter
import warnings
import jinja2
import shutil
import glob
import matplotlib.pyplot as plt 

TEMPLATE = r'''
\documentclass{article}
\usepackage{graphicx}
\usepackage{longtable}
\usepackage[paperheight=35in, paperwidth=35in, margin=10mm]{geometry}
\usepackage{array}
\usepackage{float}
\usepackage{booktabs}
\usepackage{caption}

\begin{document}

\begin{longtable}{ {% for _ in rows[0] %} >{\centering\arraybackslash}m{0.1\textwidth} {% endfor %} }
\toprule
{% for row in rows %} {% for cell in row %} \begin{minipage}[t]{\linewidth}
            \centering
            \includegraphics[width=\linewidth]{ {{ cell['image'] }} }\\
            \vspace{0.3em}
        \end{minipage} {% if not loop.last %} & {% endif %} {% endfor %}
    \\
    {% if not loop.last %} \midrule {% endif %}
{% endfor %}
\bottomrule
\end{longtable}

\end{document}
'''

@contextmanager
def temporary_directory():
    tmpdir = tempfile.mkdtemp()
    try:
        yield Path(tmpdir)
    except:
        print('\n*\n* An error occurred. The intermediate files are left in ' +
              f'\n* "{tmpdir}".\n*\n', file=sys.stderr)
        raise
    # Unlike tempfile.TemporaryDirectory, we do not want to remove the temporary
    # directory when an exception occurs because we want to be able to manually
    # inspect the directory afterwards to see what went wrong.
    shutil.rmtree(tmpdir)

def generate_pdf():
    warnings.filterwarnings("ignore") 
    

    # Load images
    rootdir = '/scratch/ondemand29/chenxil/code/mood-board/search_benchmark/ld_experiments_1007/p1/_s00'
    pathgt = rootdir + '/gt_0.00,0.60,0.00,0.40,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00.png'
    image_gt = Image.open(pathgt)
    candidate_images = glob.glob(rootdir + '/sim_*_sim*.png' )
    candidate_images_scores = np.array([float(os.path.basename(img).split('sim')[-1].split('.png')[0]) for img in candidate_images])
    
    candidate_images_below0d4_mask = candidate_images_scores < 0.4
    candidate_images_0d4to0d5_mask = np.bitwise_and(candidate_images_scores >= 0.4, candidate_images_scores < 0.5)
    candidate_images_0d5to0d6_mask = np.bitwise_and(candidate_images_scores >= 0.5, candidate_images_scores < 0.6)
    candidate_images_0d6to0d7_mask = np.bitwise_and(candidate_images_scores >= 0.6, candidate_images_scores < 0.7)
    candidate_images_0d7to0d9_mask = np.bitwise_and(candidate_images_scores >= 0.7, candidate_images_scores < 0.9)
    
    n_eval = 2
    eval_results = {
        'n_correct': [],
        'which_correct': []
    }
    rows = []
    for eval_i in range(n_eval):
        # Load model
        pretrained = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
        pretrained = "lmms-lab/llava-onevision-qwen2-7b-ov"
        model_name = "llava_qwen"
        device = "cuda"
        device_map = "auto"
        llava_model_args = {
                "multimodal": True,
                "attn_implementation": "sdpa",
            }
        overwrite_config = {}
        overwrite_config["image_aspect_ratio"] = "pad"
        llava_model_args["overwrite_config"] = overwrite_config
        tokenizer, model, image_processor, max_length = load_pretrained_model(pretrained, None, model_name, device_map=device_map, **llava_model_args)

        model.eval()
        
        path1_idx = np.random.choice(np.where(candidate_images_below0d4_mask)[0])
        path2_idx = np.random.choice(np.where(candidate_images_0d4to0d5_mask)[0])
        path3_idx = np.random.choice(np.where(candidate_images_0d5to0d6_mask)[0])
        path4_idx = np.random.choice(np.where(candidate_images_0d6to0d7_mask)[0])
        path5_idx = np.random.choice(np.where(candidate_images_0d7to0d9_mask)[0])
        path1 = candidate_images[path1_idx]
        path2 = candidate_images[path2_idx]
        path3 = candidate_images[path3_idx]
        path4 = candidate_images[path4_idx]
        path5 = candidate_images[path5_idx]
    
        image1 = Image.open(path1)
        image2 = Image.open(path2)
        image3 = Image.open(path3)
        image4 = Image.open(path4)
        image5 = Image.open(path5)
        
        candidate_images_original = [image1,image2,image3,image4,image5]
        candidate_images_original_ordering = np.array([5,4,3,2,1])
        perm = np.random.permutation(5)
        # paths_test = [path1,path2,path3,path4,path5]
        # paths_shffuled = [paths_test[i] for i in perm]
        images = [image_gt] + [candidate_images_original[i] for i in perm]
        images_gt_ordering = candidate_images_original_ordering[perm]
        # print(paths_shuffled)
        # print(images_gt_ordering)
        image_tensors = process_images(images, image_processor, model.config)
        image_tensors = [_image.to(dtype=torch.float16, device=device) for _image in image_tensors]

        # Prepare interleaved text-image input
        conv_template = "qwen_1_5"
        question = f"{DEFAULT_IMAGE_TOKEN} This is the ground truth image and I want to rank the following image in terms of its stylistic similarity to this ground truth image.\n \
                    Now, can you rank the following four images? \
                    Image 1: {DEFAULT_IMAGE_TOKEN} \n \
                    Image 2: {DEFAULT_IMAGE_TOKEN} \n \
                    Image 3: {DEFAULT_IMAGE_TOKEN} \n \
                    Image 4: {DEFAULT_IMAGE_TOKEN} \n \
                    Image 5: {DEFAULT_IMAGE_TOKEN} \n \
                    Please only answer with ranking in a list of numbers indicating the image index. \
                    For example, 1,2,3,4 means Image 1 is most similar to the ground truth in style \
                    and Image 4 is the least similar in style."
        conv = copy.deepcopy(conv_templates[conv_template])
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt_question = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
        image_sizes = [image.size for image in images]

        # Generate response
        
        cont = model.generate(
            input_ids,
            images=image_tensors,
            image_sizes=image_sizes,
            do_sample=False,
            temperature=0,
            max_new_tokens=4096,
        )
        text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)
        print(text_outputs[0])
        try:
            output_ordering = np.array([int[x] for x in text_outputs.split(',')])
            ordering_correct = output_ordering == images_gt_ordering
            eval_results['which_correct'].append(ordering_correct)
            eval_results['n_correct'].append(np.sum(ordering_correct))
        except:
            print("error.")
    
    # plot results 
    n_correct = np.array(eval_results['n_correct'])
    n_correct_freq = Counter(n_correct)
    
    fig,ax = plt.subplots()
    ax.bar(list(n_correct_freq.keys()), list(n_correct_freq.values()))
    fig.savefig('./ncorrect.pdf')
    
    exit()
            
        
    
if __name__ == '__main__':
    generate_pdf()
    
    
