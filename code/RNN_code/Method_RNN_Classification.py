'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from code.base_class.method import method
from code.utils import get_device
from code.RNN_code.Evaluate_Accuracy import Evaluate_Accuracy
import torch
from torch import nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from datetime import datetime
import pickle


class Method_RNN_Classification(method, nn.Module):
    data = None
    max_epoch = 10
    learning_rate = 1e-3
    # Recurrent cell: 'lstm' (the reported configuration), 'gru' or 'rnn'.
    # A plain RNN collapses to a constant prediction on these 500-token,
    # mostly-padding sequences; the LSTM/GRU variants learn.
    rnn_type = 'lstm'
    num_layers = 2
    hidden_size = 100
    RNN_TYPES = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}
    VocabSize = 40000
    maxLen = 500
    writer = SummaryWriter()
    # datetime.now().strftime("%b%d_%H-%M-%S")
    device = get_device(allow_mps=True)  # no sparse ops here, so MPS is fine

    def __init__(self, mName, mDescription, embed_size):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.embedding = nn.Embedding(40002,embed_size)
        self.encoder = self.RNN_TYPES[self.rnn_type](
            input_size=embed_size, hidden_size=self.hidden_size,
            num_layers=self.num_layers, bidirectional=True, dropout=0.3)
        self.dropout = nn.Dropout(0.5)  # Dropout layer after linear
        # self.batch_norm1 = nn.BatchNorm1d(128 * 4)  # BatchNorm layer
        self.linear1 = nn.Linear(self.hidden_size * 4, 200)  # first + last step, both directions
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(200, 1)
        self.sig = nn.Sigmoid()
        self.to(self.device)
    def forward(self, x):
        '''Forward propagation'''
        embeddings = self.embedding(x)
        states, hidden = self.encoder(embeddings.permute([1, 0, 2]))
        encoding = torch.cat([states[0], states[-1]], dim=1) #if it's bidirectional, choose first and last output
        #encoding = self.batch_norm1(encoding)
        #encoding = self.dropout(encoding)
        outputs = self.relu(self.linear1(encoding))
        #outputs = self.dropout(outputs)
        outputs = self.linear2(outputs)
        outputs = self.sig(outputs)

        return outputs

    def train(self, X, y):
        nn.Module.train(self, True)  # this class overrides train(), so set the mode explicitly
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=self.learning_rate)  # check here for the nn.CrossEntropyLoss doc: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        loss_function = nn.BCELoss()
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')
        for epoch in range(self.max_epoch):  # you can do an early stop if self.max_epoch is too much...
            epoch_acc = 0
            curr_batch = 0
            valid_acc = 0
            for batch_x, batch_y in zip(np.split(X, len(X) / 100), np.split(y, len(y) / 100)):
                optimizer.zero_grad()
                if curr_batch < 240:
                    y_pred = self.forward(torch.LongTensor(batch_x).to(self.device)).squeeze(1)
                    y_true = torch.FloatTensor(batch_y).to(self.device)
                    train_loss = loss_function(y_pred, y_true)
                    train_loss.backward()
                    optimizer.step()
                    accuracy_evaluator.data = {'true_y': y_true, 'pred_y': y_pred}
                    accuracy = accuracy_evaluator.evaluate()
                    self.writer.add_scalar('Loss', train_loss.item(), epoch * 240 + curr_batch)
                    self.writer.add_scalar('Accuracy', accuracy, epoch * 240 + curr_batch)
                    epoch_acc += accuracy
                else:
                    with torch.no_grad():
                        y_pred = self.forward(torch.LongTensor(batch_x).to(self.device)).squeeze(1)
                    y_true = torch.FloatTensor(batch_y).to(self.device)
                    accuracy_evaluator.data = {'true_y': y_true, 'pred_y': y_pred}
                    accuracy = accuracy_evaluator.evaluate()
                    valid_acc += accuracy
                # sche.step()
                curr_batch += 1
                if curr_batch % 10 == 0:
                    # print(y_pred, y_true)
                    print('Batch:', curr_batch, 'Accuracy:', accuracy, 'Loss:', train_loss.item())
            print('Epoch:', epoch, 'Train_Accuracy:', epoch_acc / 240, 'Valid_Accuracy:', valid_acc / 10)  # last 10 batches (1,000 reviews) are held out for validation

    @torch.no_grad()
    def test(self, X):
        nn.Module.train(self, False)  # disable dropout for inference
        output = np.array([])
        for batch_x in np.split(X, len(X)/100):
            y_pred = self.forward(torch.LongTensor(batch_x).to(self.device)).squeeze(1)
            output = np.append(output, y_pred.detach().cpu().numpy())
        return output

    @torch.no_grad()
    def train_score(self):
        nn.Module.train(self, False)
        y = self.data['train']['y']
        output = np.array([])
        for batch_x in np.split(self.data['train']['X'], len(self.data['train']['X'])/100):
            y_pred = self.forward(torch.LongTensor(batch_x).to(self.device)).squeeze(1)
            output = np.append(output, y_pred.detach().cpu().numpy())
        output = np.rint(output)
        #print(output,y)
        print("Accuracy-Score:", accuracy_score(y, output.tolist()))
        print("Precision-Score:", precision_score(y, output.tolist(), average='weighted', zero_division=0))
        print("Recall-Score:", recall_score(y, output.tolist(), average='weighted'))
        print("F1-Score:", f1_score(y, output.tolist(), average='weighted'))
        f = open('../../result/RNN_result/RNN_classification_' + 'prediction_result' + '_Train', 'wb')
        pickle.dump({'pred_y': output.tolist(), 'true_y': y}, f)
        f.close()
        return 0

    def run(self):
        print('method running...')
        print('--start training...')
        self.train(self.data['train']['X'], self.data['train']['y'])
        print('--start testing...')
        self.train_score()
        pred_y = self.test(self.data['test']['X'])
        return {'pred_y': pred_y, 'true_y': self.data['test']['y']}
