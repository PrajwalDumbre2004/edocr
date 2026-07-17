import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')
import zipfile, tempfile, shutil
import numpy as np
import h5py

# Build our model
from edocr2.keras_ocr.recognition import Recognizer
from edocr2.tools.ocr_pipelines import read_alphabet

path = 'edocr2/models/recognizer_gdts.keras'
alphabet = read_alphabet(path)
recognizer = Recognizer(alphabet=alphabet)

# Get our model's trainable layer names (layers with weights)
our_layers = [(l.name, l) for l in recognizer.model.layers if l.weights]
print(f'Our model has {len(our_layers)} layers with weights:')
for name, l in our_layers:
    print(f'  {name}: {[w.shape for w in l.weights]}')

# Extract weights from .keras zip
tmpdir = tempfile.mkdtemp()
with zipfile.ZipFile(path) as z:
    z.extract('model.weights.h5', tmpdir)
weights_path = os.path.join(tmpdir, 'model.weights.h5')

print(f'\nH5 file - checking ALL keys recursively:')
with h5py.File(weights_path, 'r') as f:
    def print_h5(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f'  {name}: shape={obj.shape}')
    f.visititems(print_h5)

shutil.rmtree(tmpdir)
