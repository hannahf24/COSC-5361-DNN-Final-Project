import copy
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

#filepaths 
trainFile= "UNSW_NB15_training-set.parquet"
testFile= "UNSW_NB15_testing-set.parquet"
outputDIR = "outputs"
os.makedirs(outputDIR, exist_ok=True) 

#variable setup
seed= 42
valSize= 0.15
batchSize= 512
maxEpochs= 100
patience= 10
lr= 1e-3
weightDecay= 1e-4
dropout= 0.3
aeEpochs= 100
aeLR= 1e-3

#balance classes
CLASS_WEIGHT_MODE= "balanced_sqrt"

# UNSW-NB15 features are extremely heavy-tailed (bytes, loads, rates). log1p before
# standardization is common in the literature and stabilises training. Set False to follow
# the proposal exactly (StandardScaler only).
USE_LOG1P = True

#load and preprocess data
drop= ["id", "label"]
target= "attack_cat"
categorical= ["proto", "service", "state"]

#method to  set random seeds for reproducibility
def set_seed(seed=seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

#method to load data 
def load_data(path):
    df= pd.read_parquet(path)
    df.columns= df.columns.str.strip()
    df[target] = (df[target].astype("object").fillna("Normal").astype(str).str.strip()
                  .replace({"Backdoors": "Backdoor", "": "Normal"}))

    for col in categorical:
        df[col] = df[col].astype("object").astype(str).str.strip()

    return df.drop(columns= [col for col in drop if col in df.columns])

#method to turn data into arrays 
def transform(df, fit=False):
    num= df[numeric].to_numpy(dtype= np.float64)
    if USE_LOG1P:
        num= np.sign(num) * np.log1p(np.abs(num))

    num= scaler.fit_transform(num) if fit else scaler.transform(num)
    cat= ohe.transform(df[categorical])
    x= np.hstack([num, cat]).astype(np.float32)
    y= labelEncoder.transform(df[target]).astype(np.int64)
    return x, y

#loader method
def make_loader(x, y, shuffle):
    dataset= TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size= batchSize, shuffle= shuffle, generator= torch.Generator().manual_seed(seed) if shuffle else None)

set_seed()
DEVICE= torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device: ", DEVICE)

#load data
fullTrain= load_data(trainFile)
test= load_data(testFile)

#print data shapes and class distribution 
print("Train: ", fullTrain.shape, "Test: ", test.shape)
print("\nTraining Set Class Distribution:")
dist= fullTrain[target].value_counts()
print(pd.DataFrame({"count": dist, "percent": (100* dist/ dist.sum()).round(2)}))    

#encode labels and train/validation split
labelEncoder= LabelEncoder().fit(fullTrain[target])
classNames= list(labelEncoder.classes_)
nClasses= len(classNames)

train, val= train_test_split( fullTrain, test_size= valSize, stratify= fullTrain[target], random_state= seed)
numeric= [col for col in train.columns if col not in categorical + [target]]
ohe= OneHotEncoder(handle_unknown= "ignore", sparse_output= False).fit(train[categorical])
scaler= StandardScaler() 

#transform train, validation, and test sets
xTrain, yTrain= transform(train, fit=True)
xVal, yVal= transform(val)
xTest, yTest= transform(test)
nFeatures= xTrain.shape[1]

print(f"Features after encoding: {nFeatures}")
print(f"Train: {xTrain.shape}, Val: {xVal.shape}, Test: {xTest.shape}")

#send data to loader 
trainLoader= make_loader(xTrain, yTrain, shuffle= True)
valLoader= make_loader(xVal, yVal, shuffle= False)
testLoader= make_loader(xTest, yTest, shuffle= False)

#class weights for weighted cross-entropy from training split
counts= np.bincount(yTrain, minlength= nClasses).astype(np.float64)
if CLASS_WEIGHT_MODE == "none":
    w= np.ones(nClasses)
else:
    w= counts.sum()/ (nClasses * np.maximum(counts, 1))
    if CLASS_WEIGHT_MODE == "balanced_sqrt":
        w= np.sqrt(w)
classWeights= torch.tensor(w, dtype=torch.float32, device=DEVICE)
print("\nClass Weights: ", dict(zip(classNames, np.round(w, 3))))

#training models setup

#train a model with early stopping and LR scheduler
def fit(model, trainLoader, valLoader, criterion, task="clf", lr=lr, weightDecay=weightDecay, maxEpochs=maxEpochs, patience=patience, name="model"):
    model.to(DEVICE)
    opt= torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
    scheduled= torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    history= {"trainLoss": [], "valLoss": [], "trainAcc": [], "valAcc": [], "lr": []}
    bestLoss, bestState, bestEpoch, bad= float("inf"), None, 0, 0
    
    #running epochs update weights if train=true
    def run_epoch(loader, train):
        model.train(train)
        totalLoss, correct, n=0.0, 0, 0
        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                xb, yb= xb.to(DEVICE), yb.to(DEVICE)
                out= model(xb)
                loss= criterion(out, xb) if task == "ae" else criterion(out, yb)
                
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                
                totalLoss += loss.item() * len(xb)
                n+= len(xb)
                
                if task == "clf":
                    correct+= (out.argmax(1) == yb).sum().item()
        return totalLoss / n, (correct / n if task == "clf" else np.nan)
        
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    
    t0= time.perf_counter()
    for epoch in range(1, maxEpochs + 1):
        trLoss, trAcc= run_epoch(trainLoader, train=True)
        vaLoss, vaAcc= run_epoch(valLoader, train=False)
        scheduled.step(vaLoss)
        
        for k, v in zip(history, [trLoss, vaLoss, trAcc, vaAcc, opt.param_groups[0]["lr"]]):
            history[k].append(v)
        
        message= f"[{name}] epoch {epoch:3d} train loss {trLoss:.4f} val loss {vaLoss:.4f}"
        if task == "clf":
            message += f" train acc {trAcc:.4f} val acc {vaAcc:.4f}"
        print(message + f" lr {opt.param_groups[0]['lr']:.1e}")
        
        if vaLoss < bestLoss - 1e-5:
            bestLoss, bestEpoch, bad= vaLoss, epoch, 0
            bestState= copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop at epoch {epoch}; best epoch {bestEpoch}")
                break
            
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    
    trainTime= time.perf_counter() - t0
    model.load_state_dict(bestState)
    history["bestEpoch"]= bestEpoch
    history["train_time_s"]= trainTime
    print(f"[{name}] training time: {trainTime:.1f}s ({len(history['trainLoss'])} epochs)")
    return history

        
#predic class labels 
@torch.no_grad()
def predict(model, X, repeats=3):
    model.eval().to(DEVICE)
    Xt= torch.from_numpy(X)
    times= []
    
    for _ in range(repeats):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
            
        t0= time.perf_counter()
        preds= [model( Xt[i:i + 4096].to(DEVICE)).argmax(1).cpu() for i in range(0, len(Xt), 4096)]
        
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
            
        times.append(time.perf_counter() - t0)
    return torch.cat(preds).numpy(), float(np.mean(times))

#count trainable weights in a model
def countParams(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
#build layers linear -> batch norm -> reLu -> dropout
def denseBlock(i, o, p):
    return [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(p)]

#baseline fnn
class BaselineFNN(nn.Module):
    def __init__(self, n_in, n_out, hidden=(256, 128, 64), dropout=dropout):
        super().__init__()
        layers, prev= [], n_in
        
        for h in hidden:
            layers+= denseBlock(prev, h, dropout)
            prev= h
            
        layers.append(nn.Linear(prev, n_out))
        self.net= nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)
    
criterion_clf = nn.CrossEntropyLoss(weight=classWeights)

#run baseline tunning on validation set
runTuning= False
bestConfig= {"lr": lr, "dropout": dropout, "hidden": (256, 128, 64)}

if runTuning:
    grid= [{"lr": lr, "dropout": d, "hidden": h}
           for lr in (1e-3, 3e-4)
           for d in (0.2, 0.3, 0.4)
           for h in ((256, 128, 64), (512, 256, 128))]
    
    tuningRows= []
    for cfg in grid:
        set_seed()
        m= BaselineFNN(nFeatures, nClasses, cfg["hidden"], cfg["dropout"])
        fit(m, trainLoader, valLoader, criterion_clf, lr=cfg["lr"], maxEpochs=40, patience=6, name=f"tune {cfg}")
        vp, _ = predict(m, xVal, repeats=1)
        tuningRows.append({**cfg, "val_macro_f1": f1_score(yVal, vp, average="macro"), "val_acc": accuracy_score(yVal, vp)})

    tuningDF= pd.DataFrame(tuningRows).sort_values("val_macro_f1", ascending=False)
    tuningDF.to_csv(os.path.join(outputDIR, "baseline_tuning.csv"), index=False)
    print(tuningDF)

    bestConfig= tuningDF.iloc[0][["lr", "dropout", "hidden"]].to_dict()
print("Baseline Config: ", bestConfig)

set_seed()
baseline= BaselineFNN(nFeatures, nClasses, bestConfig["hidden"], bestConfig["dropout"])
print(baseline, "\n\nTrainable Params:", countParams(baseline))

historyBaseline= fit(baseline, trainLoader, valLoader, criterion_clf, lr= bestConfig["lr"], name="baseline")
torch.save(baseline.state_dict(), os.path.join(outputDIR, "baseline_fnn.pt"))

#autoencoder for unsupervised pretraining
class Encoder(nn.Module):
    def __init__(self, n_in, dims=(128, 64), bottleneck=32):
        super().__init__()
        layers, prev= [], n_in
        
        for d in dims:
            layers+= [nn.Linear(prev, d), nn.BatchNorm1d(d), nn.ReLU()]
            prev= d
        
        layers+= [nn.Linear(prev, bottleneck), nn.BatchNorm1d(bottleneck), nn.ReLU()]
        self.net= nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, n_out, dims=(64, 128), bottleneck=32):
        super().__init__()
        layers, prev= [], bottleneck
        
        for d in dims:
            layers+= [nn.Linear(prev, d), nn.BatchNorm1d(d), nn.ReLU()]
            prev=d
            
        layers.append(nn.Linear(prev, n_out))
        self.net= nn.Sequential(*layers)
        
    def forward(self, z):
        return self.net(z)
    
class Autoencoder(nn.Module):
    def __init__(self, n_in, bottleneck=32):
        super().__init__()
        self.encoder= Encoder(n_in, bottleneck=bottleneck)
        self.decoder= Decoder(n_in, bottleneck=bottleneck)
        
    def forward(self, x):
        return self.decoder(self.encoder(x))
    
set_seed()
autoencoder= Autoencoder(nFeatures)
print(autoencoder, "\n\nTrainable Params: ", countParams(autoencoder))
historyAutoencoder= fit(autoencoder, trainLoader, valLoader, nn.MSELoss(), task="ae", lr=aeLR, maxEpochs=aeEpochs, name="autoencoder")
torch.save(autoencoder.state_dict(), os.path.join(outputDIR, "autoencoder.pt"))

#proposed model pretrained with classification 
class AEClassifier(nn.Module):
    def __init__(self, encoder, n_out, bottleneck=32, head_dim=64, dropout=dropout):
        super().__init__()
        self.encoder= encoder
        self.head= nn.Sequential(*denseBlock(bottleneck, head_dim, dropout), nn.Linear(head_dim, n_out))
        
    def forward(self, x):
        return self.head(self.encoder(x))
    
set_seed()
proposedModel= AEClassifier(copy.deepcopy(autoencoder.encoder), nClasses)
print(proposedModel, "\n\nTrainable Params: ", countParams(proposedModel))

historyProposedModel= fit(proposedModel, trainLoader, valLoader, criterion_clf, lr=lr, name="AE+classifier")
torch.save(proposedModel.state_dict(), os.path.join(outputDIR, "ae_classifier.pt"))

#ablation encoder not pretrained 
runAblation= True 
if runAblation:
    set_seed()
    scratch= AEClassifier(Encoder(nFeatures), nClasses)
    historyScratch= fit(scratch, trainLoader, valLoader, criterion_clf, lr=lr, name="same-arch, no pretrain")
    
#training curves & overfitting check
def plotCurves(history, title, fname, clf=True):
    ep= range(1, len(history["trainLoss"]) + 1)
    nCols= 2 if clf else 1
    fig, axes= plt.subplots(1, nCols, figsize=(6* nCols, 4))
    
    axes=np.atleast_1d(axes)
    axes[0].plot(ep, history["trainLoss"], label="train")
    axes[0].plot(ep, history["valLoss"], label="validation")
    axes[0].axvline(history["bestEpoch"], ls="--", c="gray", lw=1, label="best epoch")
    axes[0].set(xlabel="epoch", ylabel="loss", title=f"{title}: loss")
    axes[0].legend()
    
    if clf:
        axes[1].plot(ep, history["trainAcc"], label="train")
        axes[1].plot(ep, history["valAcc"], label="validation")
        axes[1].axvline(history["bestEpoch"], ls="--", c="gray", lw=1)
        axes[1].set(xlabel="epoch", ylabel="accuracy", title=f"{title}: accuracy")
        axes[1].legend()
    
    fig.tight_layout()
    fig.savefig(os.path.join(outputDIR, fname), dpi=150)
    plt.show()
    
plotCurves(historyBaseline, "Baseline FNN", "curves_baseline.png")
plotCurves(historyAutoencoder, "Autoencoder (MSE)", "curves_autoencoder.png", clf=False)
plotCurves(historyProposedModel, "Autoencoder + Classifier", "curves_ae_classifier.png")

def overfitReport(history, name):
    b= history["bestEpoch"] - 1
    gap= history["valLoss"][b] - history["trainLoss"][b]
    print(f"{name:>16}: best epoch {history['bestEpoch']:3d} | train loss {history['trainLoss'][b]:.4f}"
          f" | val loss {history['valLoss'][b]:.4f} | gap {gap:+.4f}"
          f" | relative gap {100 * gap / history['trainLoss'][b]:+.1f}%")
    
print("\nGeneralization gap at the best epoch:")
overfitReport(historyBaseline, "Baseline")
overfitReport(historyAutoencoder, "Autoencoder")
overfitReport(historyProposedModel, "Autoencoder + Classifier")

#Metrics including confusion matrices
def evaluate(model, name):
    yPred, infTime= predict(model, xTest)
    result= {
        "model": name,
        "accuracy": accuracy_score(yTest, yPred),
        "precision_macro": precision_score(yTest, yPred, average="macro", zero_division=0),
        "recall_macro": recall_score(yTest, yPred, average="macro", zero_division=0),
        "f1_macro": f1_score(yTest, yPred, average="macro", zero_division=0),
        "precision_weighted": precision_score(yTest, yPred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(yTest, yPred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(yTest, yPred, average="weighted", zero_division=0),
        "test_inference_s": infTime,
        "inference_us_per_sample": 1e6 * infTime/ len(xTest),
        "params": countParams(model),
    }
    
    print(f"\n===== {name} =====")
    print(classification_report(yTest, yPred, labels=range(nClasses),
                            target_names=classNames, digits=4, zero_division=0))
    report = classification_report(yTest, yPred, labels=range(nClasses), target_names=classNames,
                                output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(os.path.join(outputDIR, f"report_{name.replace(' ', '_')}.csv"))
    return result, yPred
    
def plotCM(yPred, name):
    cm = confusion_matrix(yTest, yPred, labels=range(nClasses))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=classNames, yticklabels=classNames, cbar=False)
    axes[0].set(title=f"{name}: counts", xlabel="predicted", ylabel="true")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=axes[1], vmin=0, vmax=1,
                xticklabels=classNames, yticklabels=classNames, cbar=False)
    axes[1].set(title=f"{name}: row-normalised (recall per class)", xlabel="predicted", ylabel="true")
    
    fig.tight_layout()
    fig.savefig(os.path.join(outputDIR, f"cm_{name.replace(' ', '_')}.png"), dpi=150)
    plt.show()
    diag_max = (cm_norm.argmax(axis=1) == np.arange(nClasses))
    print("Classes whose largest row value is NOT on the diagonal:",
          [c for c, ok in zip(classNames, diag_max) if not ok] or "none")
    
results= []
for model, name in [(baseline, "Baseline FNN"), (proposedModel, "Autoencoder + Classifier")] + ([(scratch, "Same arch no pretrain")] if runAblation else []):
    result, yPred= evaluate(model, name)
    plotCM(yPred, name)
    results.append(result)
    
#timing comparision
trainTimes= {"Baseline FNN": historyBaseline["train_time_s"], "Autoencoder + Classifier": historyAutoencoder["train_time_s"] + historyProposedModel["train_time_s"]}

if runAblation:
    trainTimes["Same arch no pretrain"]= historyScratch["train_time_s"]
    
for r in results:
    r["train_time_s"]= trainTimes[r["model"]]
    
resultsDF= pd.DataFrame(results).set_index("model")
print(f"Autoencoder pretraining {historyAutoencoder['train_time_s']:.1f}s + fine-tuning {historyProposedModel['train_time_s']:.1f}s")
print(f"Hardware: {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}")
displayCols= ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "train_time_s", "test_inference_s", "inference_us_per_sample", "params"]
print(resultsDF[displayCols].round(4).to_string())
resultsDF.to_csv(os.path.join(outputDIR, "results_summary.csv"))
with open(os.path.join(outputDIR, "histories.json"), "w") as f:
    json.dump({"Baseline": historyBaseline, "autoencoder": historyAutoencoder, "ae_classifier": historyProposedModel}, f)
    
#literature comparison
literature = pd.DataFrame([
    {"model": "Jouhari et al. (2024) - chi2 + CNN-BiLSTM", "accuracy": 0.9709, "f1_macro": 0.9727,
     "train_time_s": 440.10, "test_inference_s": 2.10, "hardware": "standard PC (unspecified)"},
    {"model": "Zhang et al. (2025) - TrailGate Transformer-BiGRU", "accuracy": 0.7865, "f1_macro": np.nan,
     "train_time_s": np.nan, "test_inference_s": np.nan, "hardware": "not reported"},
]).set_index("model")

mine = resultsDF[["accuracy", "f1_macro", "train_time_s", "test_inference_s"]].copy()
mine["hardware"] = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
comparison = pd.concat([mine, literature])
print(comparison.round(4).to_string())
comparison.to_csv(os.path.join(outputDIR, "literature_comparison.csv"))