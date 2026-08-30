#Get data
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

data = np.load('Train_MMseqs.npz')
training_data = data['data']
pdbids = data['pdbids']

#Create model
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
#num_classes1 = 8 since using q8 not q3

class Model(nn.Module):
    def __init__(self, input_size=20, hidden_size=64, num_classes=8):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            batch_first=True,
            bidirectional=True
        )

        self.out = nn.Linear(hidden_size * 2, num_classes)


    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        logits = self.out(lstm_out)
        return logits


X = training_data[:, :, 0:20]
#modify X so that the AI doesnt read the blank amino acids
seq = training_data[:, :, 50]
q8_structure = training_data[:, :, 57:65]

#convert the one-hot encoded q8 structure to a single integer for each amino acid
y = np.argmax(q8_structure, axis=2)

#convert everything to torch tensors from numpy arrays
X = torch.from_numpy(X).float() #converts likely float64 to float32
y = torch.from_numpy(y).long()
seq = torch.from_numpy(seq).float()

#split the data into training and validation sets
X_train, X_val, y_train, y_val, seq_train, seq_val = train_test_split(X, y, seq, test_size=0.2, random_state=42)

#keep together so shuffling isnt an issue
train_dataset = TensorDataset(X_train, y_train, seq_train)
val_dataset = TensorDataset(X_val, y_val, seq_val)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)

#Get loss of every single value so I can apply mask later
loss_fun = nn.CrossEntropyLoss(reduction='none') 

#create model and optimizer
model = Model(input_size=20, hidden_size=64, num_classes=8)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

#function to get the masked loss for a batch of data
def get_masked_loss(logits, y_batch, seq_batch):
    #logits: (batch_size, seq_len, num_classes)
    #but needs to be (batch, num_classes, seq_len) for cross entropy loss
   
    loss_per_position = loss_fun(logits.permute(0, 2, 1), y_batch)

    #ignore padded positions
    masked_loss = loss_per_position * seq_batch
    loss = masked_loss.sum() / seq_batch.sum()  # average loss over non-padded positions
    return loss

#function to get masked accuracy for a batch
def get_masked_accuracy(logits, y_batch, seq_batch):
    # logits: (batch, seq_len, num_classes)
    predictions = torch.argmax(logits, dim=2)  # predicted class per position

    correct = (predictions == y_batch).float()  # 1.0 is correct and 0.0 is wrong
    masked_correct = correct * seq_batch         # zero out padded positions

    accuracy = masked_correct.sum() / seq_batch.sum()
    return accuracy


num_epochs = 30

for epoch in range(num_epochs):
    
    # TRAINING 
    model.train() 
    total_train_loss = 0
    total_train_accuracy = 0
    
    for X_batch, y_batch, seq_batch in train_dataloader:

        #save the batch's data
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        seq_batch = seq_batch.to(device)

        optimizer.zero_grad()          # clear old gradients before computing new ones
        logits = model(X_batch)        
        loss = get_masked_loss(logits, y_batch, seq_batch)
        loss.backward()                # compute gradients
        optimizer.step()               # update the model's weights using those gradients
        
        total_train_loss += loss.item()
        total_train_accuracy += get_masked_accuracy(logits, y_batch, seq_batch).item()

    avg_train_loss = total_train_loss / len(train_dataloader)
    avg_train_accuracy = total_train_accuracy / len(train_dataloader)

    # VALIDATION
    model.eval() 
    total_val_loss = 0
    total_val_accuracy = 0
    
    with torch.no_grad(): 
        for X_batch, y_batch, seq_batch in val_dataloader:
            #save the batch's data
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            seq_batch = seq_batch.to(device)

            logits = model(X_batch)
            loss = get_masked_loss(logits, y_batch, seq_batch)

            total_val_accuracy += get_masked_accuracy(logits, y_batch, seq_batch).item()
            total_val_loss += loss.item()
    
    avg_val_loss = total_val_loss / len(val_dataloader)
    avg_val_accuracy = total_val_accuracy / len(val_dataloader)

    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Train Accuracy: {avg_train_accuracy:.4f} | Val Loss: {avg_val_loss:.4f} | Val Accuracy: {avg_val_accuracy:.4f}")


torch.save(model.state_dict(), "bilstm_q8_model.pt")
print("Model saved to bilstm_q8_model.pt")