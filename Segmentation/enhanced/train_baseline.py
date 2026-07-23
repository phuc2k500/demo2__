import os
import argparse
import json
import numpy as np
import pandas as pd
import cv2

import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, Input, Concatenate, BatchNormalization, Reshape, Conv2DTranspose
from tensorflow.keras.models import Model, Sequential

from pycocotools.coco import COCO
from common import seed_everything, load_config, get_binary_mask_from_coco, calculate_metrics, save_environment, ensure_dir

class CocoKerasSequence(tf.keras.utils.Sequence):
    def __init__(self, img_dir, ann_file, batch_size=4, img_size=(160, 160), is_training=True):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.img_ids = list(self.coco.imgs.keys())
        self.batch_size = batch_size
        self.img_size = img_size
        self.is_training = is_training
        
        # We need to maintain state for shuffling
        self.indices = np.arange(len(self.img_ids))
        if self.is_training:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.img_ids) / float(self.batch_size)))
        
    def on_epoch_end(self):
        if self.is_training:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        batch_images = []
        batch_masks = []
        
        for i in batch_indices:
            img_id = self.img_ids[i]
            img_info = self.coco.loadImgs(img_id)[0]
            img_path = os.path.join(self.img_dir, img_info['file_name'])
            
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, self.img_size)
            batch_images.append(image.astype(np.float32) / 255.0)
            
            mask = get_binary_mask_from_coco(self.coco, img_id, (img_info['height'], img_info['width']))
            mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
            batch_masks.append(mask.astype(np.float32)[..., np.newaxis])
            
        return np.array(batch_images), np.array(batch_masks)

def build_custom_unet(input_shape=(160, 160, 3)):
    inputs = Input(shape=input_shape)

    #layer1
    conv1 = Conv2D(64, 5, padding = 'same', activation = 'relu')(inputs)
    batch_norm1=BatchNormalization()(conv1)
    conv2= Conv2D(64, 5, padding ="same", activation = 'relu')(batch_norm1)
    batch_norm2=BatchNormalization()(conv2)
    MaxPool1 = MaxPooling2D(pool_size=(2,2))(batch_norm2)
    skip1 = conv2

    #layer 2
    conv3 = Conv2D(128, 3, padding = 'same', activation = 'relu')(MaxPool1)
    batch_norm3=BatchNormalization()(conv3)
    conv4= Conv2D(128, 3, padding ="same", activation = 'relu')(batch_norm3)
    batch_norm4=BatchNormalization()(conv4)
    MaxPool2 = MaxPooling2D(pool_size=(2,2))(batch_norm4)
    skip2 = conv4

    #layer 3
    conv5 = Conv2D(256, 3, padding = 'same', activation = 'relu')(MaxPool2)
    batch_norm5=BatchNormalization()(conv5)
    conv6= Conv2D(256, 3, padding ="same", activation = 'relu')(batch_norm5)
    batch_norm6=BatchNormalization()(conv6)
    MaxPool3 = MaxPooling2D(pool_size=(2,2))(batch_norm6)
    skip3 = conv6

    #layer 4
    conv7= Conv2D(512, 3, padding = 'same', activation = 'relu')(MaxPool3)
    batch_norm7=BatchNormalization()(conv7)
    conv8= Conv2D(512, 3, padding ="same", activation = 'relu')(batch_norm7)
    batch_norm8=BatchNormalization()(conv8)
    MaxPool4 = MaxPooling2D(pool_size=(2,2))(batch_norm8)
    skip4 = conv8

    #mid convolution block
    conv9 =  Conv2D(1024, 3, padding ="same")(MaxPool4)

    #DECODER BLOCK
    up1 = Conv2DTranspose(512, (2,2), strides = 2, padding ="same")(conv9)
    connect_skip4 = Concatenate()([up1,skip4])
    conv10 = Conv2D(512, 5, padding="same", activation = 'relu')(connect_skip4)
    batch_norm10=BatchNormalization()(conv10)
    conv11 = Conv2D(512, 3, padding="same", activation = 'relu')(batch_norm10)

    up2 = Conv2DTranspose(256, (2,2), strides = 2, padding ="same")(conv11)
    connect_skip3 = Concatenate()([up2,skip3])
    conv12 = Conv2D(256, 5, padding="same", activation = 'relu')(connect_skip3)
    batch_norm11=BatchNormalization()(conv12)
    conv13 = Conv2D(256, 3, padding="same", activation = 'relu')(batch_norm11)

    up3 = Conv2DTranspose(128, (2,2), strides = 2, padding ="same")(conv13)
    connect_skip2 = Concatenate()([up3,skip2])                                                                                                                                                                                                                                                                                                                                                                                                                                                                              
    conv14 = Conv2D(128, 5, padding="same", activation = 'relu')(connect_skip2)
    batch_norm12=BatchNormalization()(conv14)
    conv15 = Conv2D(128, 3, padding="same", activation = 'relu')(batch_norm12)

    up4 = Conv2DTranspose(64, (2,2), strides = 2, padding ="same")(conv15)
    connect_skip1 = Concatenate()([up4,skip1])
    conv16 = Conv2D(64, 5, padding="same", activation = 'relu')(connect_skip1)
    batch_norm13=BatchNormalization()(conv16)
    conv17 = Conv2D(64, 3, padding="same", activation = 'relu')(batch_norm13)

    conv_final = Conv2D(1, 1, activation='sigmoid', padding='same')(conv17)
    model = Model(inputs=inputs, outputs=conv_final)
    return model

def build_custom_fcn(input_shape=(160, 160, 3)):
    def custom_cnn(shape):
        model = Sequential()
        model.add(Conv2D(16, (3,3), activation='relu', padding='same', input_shape=shape))
        model.add(MaxPooling2D((2,2), padding='same'))
        model.add(Conv2D(32, (3,3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2,2), padding='same'))
        model.add(Conv2D(64, (3,3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2,2), padding='same'))
        model.add(Conv2D(128, (3,3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2,2), padding='same'))
        return model

    base_model = custom_cnn(input_shape)
    x = base_model.output

    x = Conv2DTranspose(128, (2, 2), strides=(2, 2), activation='relu', padding='same')(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)

    x = Conv2DTranspose(64, (2, 2), strides=(2, 2), activation='relu', padding='same')(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)

    x = Conv2DTranspose(32, (2, 2), strides=(2, 2), activation='relu', padding='same')(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)

    x = Conv2DTranspose(16, (2, 2), strides=(2, 2), activation='relu', padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)

    x = Conv2D(1, (1, 1), activation='sigmoid', padding='same')(x)
    model = Model(inputs=base_model.input, outputs=x)
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--model', required=True, choices=['custom_unet', 'custom_fcn'])
    args = parser.parse_args()
    
    config = load_config(args.config)
    seed_everything(config.get('seed', 42))
    
    out_dir = os.path.join(config['paths']['outputs_dir'], args.model)
    ensure_dir(out_dir)
    save_environment(out_dir)
    import shutil
    shutil.copy(args.config, os.path.join(out_dir, 'config.snapshot.yaml'))
    
    train_dir = config['data']['train_dir']
    valid_dir = config['data']['valid_dir']
    test_dir = config['data']['test_dir']
    
    batch_size = config['training'].get(args.model, {}).get('batch_size', 4)
    epochs = config['training'].get(args.model, {}).get('epochs', 50)
    lr = config['training'].get(args.model, {}).get('learning_rate', 0.0001)
    patience = config['training'].get(args.model, {}).get('patience', 10)
    
    # Original scripts used 160x160
    img_size = (160, 160)
    
    train_gen = CocoKerasSequence(train_dir, os.path.join(train_dir, '_annotations.coco.json'), batch_size, img_size, is_training=True)
    valid_gen = CocoKerasSequence(valid_dir, os.path.join(valid_dir, '_annotations.coco.json'), batch_size, img_size, is_training=False)
    
    if args.model == 'custom_unet':
        model = build_custom_unet()
    else:
        model = build_custom_fcn()
        
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='binary_crossentropy')
    
    # Custom training loop to save threshold correctly, or just use fit
    # Let's use standard fit and then evaluate threshold
    best_model_path = os.path.join(out_dir, 'best_model.weights.h5')
    checkpointer = tf.keras.callbacks.ModelCheckpoint(best_model_path, monitor='val_loss', mode='min', save_best_only=True, save_weights_only=True)
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, mode='min')
    
    history = model.fit(train_gen, validation_data=valid_gen, epochs=epochs, callbacks=[checkpointer, early_stopping])
    
    hist_df = pd.DataFrame(history.history)
    hist_df['epoch'] = np.arange(1, len(hist_df) + 1)
    hist_df.rename(columns={'loss': 'train_loss'}, inplace=True)
    hist_df.to_csv(os.path.join(out_dir, 'history.csv'), index=False)
    
    model.load_weights(best_model_path)
    
    # Threshold selection on validation set
    valid_coco = COCO(os.path.join(valid_dir, '_annotations.coco.json'))
    all_true_val = []
    all_pred_val = []
    for img_id in valid_coco.imgs:
        img_info = valid_coco.loadImgs(img_id)[0]
        img_path = os.path.join(valid_dir, img_info['file_name'])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        image = image.astype(np.float32) / 255.0
        
        pred = model.predict(np.expand_dims(image, 0), verbose=0)[0, ..., 0]
        pred = cv2.resize(pred, (img_info['width'], img_info['height']), interpolation=cv2.INTER_NEAREST)
        
        true_mask = get_binary_mask_from_coco(valid_coco, img_id, (img_info['height'], img_info['width']))
        all_true_val.append(true_mask.ravel())
        all_pred_val.append(pred.ravel())
        
    true_concat_val = np.concatenate(all_true_val)
    pred_concat_val = np.concatenate(all_pred_val)
    
    best_f1 = 0
    best_thresh = 0.5
    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        m = calculate_metrics(true_concat_val, (pred_concat_val > th).astype(np.uint8))
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_thresh = th
            
    with open(os.path.join(out_dir, 'threshold.json'), 'w') as f:
        json.dump({'threshold': float(best_thresh)}, f)
        
    # Test Evaluation
    test_coco = COCO(os.path.join(test_dir, '_annotations.coco.json'))
    all_true_test = []
    all_pred_test = []
    
    preds_dir = os.path.join(out_dir, 'predictions')
    ensure_dir(preds_dir)
    
    for img_id in test_coco.imgs:
        img_info = test_coco.loadImgs(img_id)[0]
        img_path = os.path.join(test_dir, img_info['file_name'])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, img_size)
        image = image.astype(np.float32) / 255.0
        
        pred = model.predict(np.expand_dims(image, 0), verbose=0)[0, ..., 0]
        pred = cv2.resize(pred, (img_info['width'], img_info['height']), interpolation=cv2.INTER_NEAREST)
        pred_bin = (pred > best_thresh).astype(np.uint8)
        
        true_mask = get_binary_mask_from_coco(test_coco, img_id, (img_info['height'], img_info['width']))
        all_true_test.append(true_mask.ravel())
        all_pred_test.append(pred_bin.ravel())
        
        stem = os.path.splitext(img_info['file_name'])[0]
        cv2.imwrite(os.path.join(preds_dir, f"{stem}.png"), pred_bin * 255)
        
    true_concat_test = np.concatenate(all_true_test)
    pred_concat_test = np.concatenate(all_pred_test)
    metrics_test = calculate_metrics(true_concat_test, pred_concat_test)
    
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_test, f, indent=4)

if __name__ == '__main__':
    main()
