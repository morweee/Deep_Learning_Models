import os
import torch
from code.RNN_code.Method_RNN_Generation import Method_RNN_Generation
from code.RNN_code.Dataset_Loader_Generation import Dataset_Loader

data_obj = Dataset_Loader('stage_4', '')
data_obj.dataset_source_folder_path = '../../data/RNN_data/text_generation/'
data_obj.dataset_source_file_name = 'processedData'

# load weight before init RNN Method
wordDict = data_obj.loadWordDict()
vocabSize = len(wordDict) // 2

model = Method_RNN_Generation('RNN', '', vocabSize)
model.wordDict = wordDict
# script_RNN_Generation.py saves to result/RNN_result/model; the committed copy of the trained weights is model.zip
model_path = '../../result/RNN_result/model'
if not os.path.exists(model_path):
    model_path += '.zip'
model.load_state_dict(torch.load(model_path, map_location=model.device))
try:
    while True:
        model.generate_joke()
except (EOFError, KeyboardInterrupt):
    pass
