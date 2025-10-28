import torch
import torch.nn as nn
import torch.optim as optim
from config import CN
from data_generator import MyDataset
import sys
from torch.utils.data import DataLoader
from utils import tick, generate_f1_score
import os
import time


## Evaluate function
def eval_model(model, loss_func, patient_ids, patient_dict):
    """
    Evaluate the model on given patient_ids
    :param model:
    :param patient_ids:
    :param patient_dict:
    :param loss_func:
    :return:
    """
    dataset = MyDataset(patient_ids, patient_dict, is_dev=True)
    dataloader = DataLoader(dataset, batch_size=CN.batch_size, shuffle=False)

    steps = (len(dataset) + CN.batch_size - 1) // CN.batch_size

    model.eval()
    total_loss = 0
    total_f1 = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tp = 0
    tn = 0
    fp = 0
    fn = 0
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            #labels = labels.unsqueeze(1)
            #labels = labels.float()
            labels = labels.long()

            outputs = model(inputs)

            #labels = labels.squeeze(1).long()
            loss = loss_func(outputs, labels)

            total_loss += loss.item()

            if CN.use_binary_classification:
                probs = torch.sigmoid(outputs)
                preds = (probs > CN.pred_threshold).float()
            else:
                preds = torch.argmax(outputs, dim=1)
            f1, true_pos, true_neg, false_pos, false_neg = generate_f1_score(preds, labels)
            total_f1 += f1
            tp += true_pos
            tn += true_neg
            fp += false_pos
            fn += false_neg
        avg_loss = total_loss/steps
        avg_f1 = total_f1/steps
        print (f" validation loss = {avg_loss:.4f}, f1 = {avg_f1:.4f}")
    return(avg_loss, avg_f1, tp, tn, fp, fn)


## train function
def train_model(model, model_name, patient_ids, patient_dict,
          loss_func, num_epochs = 20, patient_ids_dev = None,
          writer = None, lr = 0.0001, optimizer = None, patience=None):
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    if writer is not None:
        writer.add_text("Learning Rate",str(lr))
        writer.add_text("Number of epochs",str(num_epochs))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print (f"Using device: {device}")
    # Learning rate scheduler
    if CN.use_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

    # Prepare the data generator
    dataset = MyDataset(patient_ids, patient_dict)
    dataloader = DataLoader(dataset, batch_size=CN.batch_size, shuffle=True,
                            num_workers=CN.workers, pin_memory=True)

    if patient_ids_dev is not None:
        dataset_dev = MyDataset(patient_ids_dev, patient_dict, is_dev = True)
        dataloader_dev = DataLoader(dataset_dev, batch_size=CN.batch_size, shuffle=False)

        print (f"number of patients dev = {len(patient_ids_dev)}")
        print (f"length of dev dataloader = {len(dataloader_dev)}, len = {len(dataloader)}")

    steps_per_epoch = (len(dataset) + CN.batch_size - 1) // CN.batch_size

    losses = []
    f1_scores = []
    dev_losses = []
    global_step = 0

    for epoch in range(num_epochs):
        t0 = time.time()
        if epoch and epoch%50 == 0:
            dir_name = f"{CN.model_dir}/{model_name}"
            torch.save(model.state_dict(), f"{dir_name}/{model_name}.{epoch}.pth")
        model.train()
        running_loss = 0.0
        lineno = [0]

        #t0 = time.time()
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            #t1 = time.time()
            #print (f"Time taken in dataloder enumerate is {t1-t0}")
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            # reshape
            #labels = labels.unsqueeze(1)
            #labels = labels.float()

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)  # (batch_size, 6)

            # Compute loss
            #labels = labels.squeeze(1).long()
            loss = loss_func(outputs, labels)

            # Backprop and optimization
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if 0 and (batch_idx + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], "
                      f"Batch [{batch_idx + 1}/{steps_per_epoch}], "
                      f"Loss: {loss.item():.4f}")
            tick(lineno, steps_per_epoch)

        avg_train_loss = running_loss / steps_per_epoch
        losses.append(avg_train_loss)

        if writer is not None:
            writer.add_scalar(f"training loss", avg_train_loss, global_step)

        print(f" Epoch [{epoch + 1}/{num_epochs}], "
              f"Average Training Loss: {avg_train_loss:.4f}")


        #evaluate model
        if patient_ids_dev is not None:
            avg_dev_loss, avg_f1, true_pos, true_neg, false_pos, false_neg = eval_model(model,
                                                                                        loss_func,
                                                                                        patient_ids_dev, patient_dict)
            dev_losses.append(avg_dev_loss)
            f1_scores.append(avg_f1)
            if writer is not None:
                writer.add_scalar(f"validation loss", avg_dev_loss, global_step)
                writer.add_scalar(f"micro_f1_score", avg_f1, global_step)
            if CN.use_scheduler:
                scheduler.step(avg_dev_loss)

        global_step += 1

        t1 = time.time()
        #print(f"Time taken in one epoch is {t1 - t0}")

        # implement patience
        if patience is not None and epoch > 100 and len(f1_scores) > patience and \
            f1_scores[-1] < sum(f1_scores[-patience:])/patience:
            print (f"WARNING: Stopping training at {epoch}, ran out of patience {patience}")
            break

        #t1 = time.time()
        #print (f"Time {t1-t0:0.3f}")

    print("Training Completed!")
    return model, losses, dev_losses, f1_scores

#evaluate fnn model
def eval_fnn_model(model, dataset, loader, loss_func, batch_size = CN.batch_size):
    steps = (len(dataset) + batch_size - 1) // batch_size
    model.eval()
    total_loss = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(loader):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs, _ = model(inputs)
            if loss_func:
                loss = loss_func(outputs, labels)
                total_loss += loss.item()
            xx = torch.argmax(outputs, dim=1)
            all_predictions.extend([x.item() for x in xx])
            all_labels.extend([x.item() for x in labels])
        all_predictions = torch.tensor(all_predictions)
        all_labels = torch.tensor(all_labels)
        f1, tp, tn, fp, fn = generate_f1_score(all_predictions, all_labels, 6)
        avg_loss = total_loss / steps
        print(f" validation loss = {avg_loss:.4f}, f1 = {f1:.4f}")
    return (avg_loss, f1, tp, tn, fp, fn)

#train fnn model
def train_fnn_model(model, model_name, train_dataset, train_loader,
          loss_func, num_epochs = 20, dev_dataset = None, dev_loader = None,
          writer = None, lr = 0.0001, optimizer = None, patience=None, batch_size = CN.batch_size):

    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    if writer is not None:
        writer.add_text("Learning Rate",str(lr))
        writer.add_text("Number of epochs",str(num_epochs))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print (f"Using device: {device}")
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.99, patience=4)

    # Prepare the data generator
    steps_per_epoch = (len(train_dataset) + batch_size - 1) // batch_size
    print (f"steps_per_epoch = {steps_per_epoch}, batch_size = {batch_size}")

    losses = []
    f1_scores = []
    dev_losses = []
    global_step = 0

    for epoch in range(num_epochs):
        if epoch and epoch%50 == 0:
            dir_name = f"{CN.model_dir}/{model_name}"
            torch.save(model.state_dict(), f"{dir_name}/{model_name}.{epoch}.pth")
        model.train()
        running_loss = 0.0
        lineno = [0]

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs, _  = model(inputs)  # (batch_size, 6)

            # Compute loss
            loss = loss_func(outputs, labels)

            # Backprop and optimization
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if 0 and (batch_idx + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], "
                      f"Batch [{batch_idx + 1}/{steps_per_epoch}], "
                      f"Loss: {loss.item():.4f}")
            tick(lineno, steps_per_epoch)

        avg_train_loss = running_loss / steps_per_epoch
        losses.append(avg_train_loss)

        if writer is not None:
            writer.add_scalar(f"training loss", avg_train_loss, global_step)

        print(f" Epoch [{epoch + 1}/{num_epochs}], "
              f"Average Training Loss: {avg_train_loss:.4f}")


        #evaluate model
        if dev_loader is not None:
            avg_dev_loss, avg_f1, true_pos, true_neg, false_pos, false_neg = eval_fnn_model(model, dev_dataset,
                                                                                            dev_loader, loss_func, batch_size=batch_size)
            dev_losses.append(avg_dev_loss)
            f1_scores.append(avg_f1)
            if writer is not None:
                writer.add_scalar(f"validation loss", avg_dev_loss, global_step)
                writer.add_scalar(f"micro_f1_score", avg_f1, global_step)
            scheduler.step(avg_dev_loss)
            lr = optimizer.param_groups[0]['lr']
            writer.add_scalar("learning rate", lr, global_step)

        global_step += 1

        # implement patience
        if patience is not None and epoch > 100 and len(f1_scores) > patience and \
            f1_scores[-1] < sum(f1_scores[-patience:])/patience:
            print (f"WARNING: Stopping training at {epoch}, ran out of patience {patience}")
            break

    print("Training Completed!")
    return model, losses, dev_losses, f1_scores

if __name__ == '__main__':
    # Your main code goes here
    pass