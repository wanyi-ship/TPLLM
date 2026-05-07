# TPLLM

A Traffic Prediction Framework Based on Pretrained Large Language Models

## Project Overview

This project is a code reproduction implementation of the paper **"TPLLM: A Traffic Prediction Framework Based on Pretrained Large Language Models"**.

TPLLM innovatively applies pretrained large language models (GPT2) to traffic flow prediction tasks, achieving efficient time series forecasting through the following core modules:

- **TrafficEmbedding**: Traffic data embedding layer that converts raw traffic data into high-dimensional vector representations
- **TPLLM-Lite**: A lightweight prediction model based on GPT2, leveraging pretrained language model knowledge for time series prediction

## Technical Architecture

```
Input Traffic Data → TrafficEmbedding → GPT2 Backbone → Prediction Output
       ↓                  ↓                ↓              ↓
   Time Series      Dimension Mapping   Sequence      Regression
   Signal (1D)      (1D → 768D)       Modeling      Prediction
                                    (Self-Attention)
```

### Core Components

| Component | Description |
|-----------|-------------|
| `TrafficEmbedding` | 1D convolutional embedding layer that maps traffic data to GPT2 hidden dimension |
| `TPLLM_Lite` | Main model containing GPT2 backbone and regression head |
| `create_dataset` | Dataset construction utility supporting sliding window splitting |

## Environment Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.0+
- NumPy
- Matplotlib

## Installation Guide

```bash
# 1. Clone the repository
git clone https://github.com/your-repo/TPLLM.git
cd TPLLM

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# Or install core dependencies directly via pip
pip install torch transformers numpy matplotlib
```

## Quick Start

### Data Description

The project uses simulated sine wave data for demonstration:

```python
# Generate simulated traffic data (sine wave + Gaussian noise)
traffic_data = np.sin(t) + np.random.normal(0, 0.1, time_steps)
```

### Running Training and Prediction

```bash
python main.py
```

After training completes, the prediction results will be saved as `sine_prediction.png`.

### Code Structure Overview

```python
# 1. Environment verification
import torch
from transformers import GPT2Config, GPT2Model

# 2. Data preparation
X, y = create_dataset(traffic_data, lookback=12)  # Sliding window size 12

# 3. Model construction
model = TPLLM_Lite(lookback=12)

# 4. Training configuration
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 5. Training loop
for epoch in range(num_epochs):
    # Forward propagation, loss calculation, backpropagation, parameter update
    ...

# 6. Prediction and visualization
model.eval()
preds = model(X)
```

### Hyperparameter Description

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback` | 12 | Input sequence length (time window) |
| `d_model` | 768 | Embedding dimension (consistent with GPT2 hidden layer) |
| `lr` | 0.0001 | Learning rate |
| `batch_size` | 16 | Batch size |
| `num_epochs` | 100 | Number of training epochs |

## Project File Structure

```
TPLLM/
├── main.py              # Main program entry
├── requirements.txt     # Dependency list
├── README.md            # Chinese documentation
├── README.en.md         # English documentation
├── LICENSE              # Project license
└── sine_prediction.png  # Prediction results output
```

## Experimental Results

Model validation using sine wave data:

- Loss function: MSE (Mean Squared Error)
- Training epochs: 100 epochs
- The model can effectively capture periodic patterns and perform future value prediction

## Future Improvement Directions

1. **Real Dataset Support**: Integrate real traffic datasets such as PEMS-BAY, METR-LA
2. **Model Variants**: Try larger-scale pretrained models like GPT2-medium/large
3. **Multi-step Prediction**: Extend to multi-step future prediction capability
4. **Comparative Experiments**: Compare with traditional time series models (LSTM, GRU, Transformer)

## Notes

- This project is a code reproduction for academic research purposes
- For application to actual traffic prediction systems, please refer to the original paper for sufficient verification
- Simulated data is only used to verify framework feasibility

## Acknowledgement

This code is implemented based on the paper **"TPLLM: A Traffic Prediction Framework Based on Pretrained Large Language Models"**, following its core design philosophy.

## License

This project uses the MIT License - see the [LICENSE](LICENSE) file for details
