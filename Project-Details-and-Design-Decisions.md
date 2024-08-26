
In this document, I will go through the steps I followed in this object detection project.

## Table of Contents

- [Initial Research](#InitialResearch)
- [Initialization](#Initialization)
- [Dataset](#Dataset)
- [Augmentations](#Augmentations)
- [Model Architecture ](#ModelArchitecture)
- [Training](#Training)
- [Results](#Results)
- [Conclusion](#Conclusion)

## Initial Research
I have read through recent research and publications on object detection and checked open-source implementations. There are many Yolo versions, I have heard of Ultralytics and Deci versions of Yolo before, and I checked them. Deci has a Neural Architecture Search (NAS) engine and they [engineered Yolo](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md) to work more efficiently and accurately. Both Ultralytics and Deci have big repositories and many dependencies, but I wanted something I could kind of start from scratch, and control most of the parameters. I found several quick implementations of Yolov3 and [took this repository](https://github.com/aladdinpersson/Machine-Learning-Collection/tree/master/ML/Pytorch/object_detection/YOLOv3) as my base, and built the project on top of it. In addition to this repository as a base, I used GitHub Copilot, ChatGPT, and Claude Sonnet 3.5 as my coding and brainstorming companions.

## Initialization
Please start with creating a custom conda environment and installing the necessary Python packages.

`conda create --name yolov3 python==3.10`

`conda activate yolov3`

`pip install -r requirements.txt `

## Dataset 
As in the instructions of the task, I checked the COCO dataset, its web page, and the annotation format. There are train, validation, and test datasets for 80 classes. I downloaded the "instances_train2017.json" file and put it in the "annotations" folder. Since the task is to implement a working version of object detection, I wanted to work on a smaller task than 80 classes. I chose to go with **3** classes, person, bicycle, and car from the COCO dataset. GPT told me around 1500 images per class is okay to get some performance on the network. Considering objects occur multiple times in a scene, I wanted to count instances and unique image numbers and download a relatively equally distributed dataset. So with 

`python download_dataset.py`

one can choose the number of instances and classes to download from the COCO dataset. It will create necessary folders and put downloaded images into it. Later, this dataset is split into training and validation with %80 and %20 percent respectively. To do the split, use 

`python split_dataset.py`

and you can observe the number of occurrences of each object and their split in the training and validation set. Resulted training and validation JSON files are written to coco annotations folder. In the end, if you also run the scripts, there are **4529 images in the training and 1132 images in the validation** set.

The _dataloader.py_ has a custom data loader that uses the CocoDetection class of torch-vision to load COCO data format and prepares it for augmentation and Yolo-style annotation conversion. The necessary anchor creation of Yolov3 happens inside this custom data loader and the output is the image and target anchors. If you want to visualize the images and corresponding ground truth bounding boxes, just run `python dataloader.py`.

## Augmentations
In the base implementation, there were augmentations from the albumentations library, I used it with a few changes. For the training dataset, I do not change the aspect ratio, do rescaling to 416 image size, due to the network being trained on that size. There is padding with zeros if needed, and Color Jitter after that. Flipping, rotation, gaussian noise addition, blur, and other augmentations are added with limited possibility, and at the end, the image is normalized and changed to a tensor, ready to be used in pytorch training. In the validation part, there is limited augmentation just including rescaling, padding, and normalization. I found this [copy-paste augmentation](https://github.com/conradry/copy-paste-aug?tab=readme-ov-file) as an effective way to increase the less representative classes. I did not use it since the classes I chose are available in a large amount of numbers. But this can be an effective method to use if needed.

## Model Architecture 
Model architecture is defined in _model.py_ with Pytorch. It is a Darknet53 network with additional layers to get 3 different outputs with different anchor scales and sizes. Network architecture can be seen in Figure 1. 

![image](https://github.com/user-attachments/assets/6fbf37c9-ff7f-432e-b3ce-59c3a4f348dd)

Figure 1: Yolov3 Network Architecture 

I did not play with the architecture, because I wanted to use transfer learning from the network trained on the Pascal VOC dataset. In the base implementation, they shared [Yolov3 trained weights](https://www.kaggle.com/datasets/1cf520aba05e023f2f80099ef497a8f3668516c39e6f673531e3e47407c46694) on the Pascal VOC dataset of 20 classes. But the problem is, because I have only 3 classes, the network structure does not match because output layer feature numbers are dependent on the number of classes. The _load_pretrained_weights_ function inside _utils.py_ takes care of the feature size mismatch between the pre-trained network the the network I am going to train with 3 classes. It finds the layers with a mismatch, initializes them with Xavier initialization, and freezes gradients of all the rest of the backbone layer weights. In the end, I **do not train 61.5 million weights**, but just 43.2 thousand. This makes it suitable to train the model faster because its weights have learned features of images. On the other hand, it has learned 20 classes, and its bounding boxes, but now I am forcing it to downscale it to 3 classes just with 43 thousand parameters. For example, in both the COCO and Pascal VOC datasets, there is an airplane class. There are images of airplanes in my small dataset because, in some frames, they exist together with cars and people. But now, I should not detect airplanes, and kill all learned features in the pre-trained network. This has increased the possibility of having more false positives and low recall.

## Training
The _train.py_ script defines the training and validation functions, as well as the whole training pipeline. I started with initializing an **MLflow **run. This helps track all important features and later visualize them or compare runs to each other. It has more powerful tools to even save model weights, example output images, and save the repository that made that run possible, but in this example, I used it in a simple manner. After MLflow initialization, the model is defined with 3 classes, optimizer is initialized only for weights that have gradients, and a learning rate scheduler is initialized so that there is a smoother transition to fine-grained results. The loss function consists of no object loss, object loss, box loss, and class loss. I used linear combinations of these losses because changing their contribution did not change the result. Datasets are loaded with a custom dataset loader, and if the aim is to just try the training pipeline, the subset variable can be set to True so that a small portion of the dataset is loaded and used. In the training pipeline, we check validation loss and accuracies every second epoch and save the model if the validation loss decreases. Additionally, checking mAP 0.5 calculation happens after the 10th epoch and every 4th epoch because in the beginning, there are a lot of false positives and it takes a very long time to evaluate and do non-max suppression. All important features are logged inside the MLflow run and can be visualized later. 

## Design Decisions
`config.py` includes most of the parameters used throughout the project. Number of workers are used in dataloading, for parallel loading of multiple images and annotation targets. The batch size was selected as 16 because I used my own laptop GPU to do the training, so 16 was a feasible solution. The image size was already set to 416 due to pre-trained weights, number of classes was chosen as 3 to simplify the task. The learning rate is chosen after a few epoch trial trainings with different values, but this step can be automated with warmup epochs to better decide on the learning rate. Weight decay is used inside the optimizer to avoid overfitting and penalizes large weights. The confidence threshold was hard to choose, I played between 0.5 to 0.75 because there were many false positive predictions. mAP threshold is chosen as 0.5 to calculate a common metric. The non-max suppression IoU threshold is chosen as 0.45 because I saw it was the default value in the base project. 
The anchor matrix is a very important variable to decide and it affects prediction quality significantly. It defines the possible heights and widths of all predictable anchor boxes relative to the image size. I used the original anchor box values because the dataset is COCO, but in case if one is going to do object detection on a custom dataset very different than COCO, it requires generating new anchor box values. In this case, one would collect data on the widths and heights of the bounding boxes in the custom dataset and run these through K-means clustering with the intersection of union as the distance measure. The resulting centroids would be the anchor box values.

## Results
After running the training for 60 epochs, and saving all important variables to MLflow, how the training looks can be seen in Figure 2. I checked train and validation losses, they are aligned and it does not show overfitting. mAP 0.5 scores are shown with a 0.5 confidence score limit so that it takes less time for the non-max suppression algorithm. I researched later ways to improve the speed of non-max suppression but did not implement it, it can be something to add to do list. It has a good starting point on the mAP score, due to pre-trained weights from the Pascal VOC dataset. In Figure 3, there are precision-recall curve plots of all 3 classes. It can be seen that the curve begins with very high precision at low recall values, indicating the model is very confident and accurate for its top predictions. Precision slowly declines as recall increases around 0.4 indicating that there is good performance across a range of confidence thresholds. Around 0.5-0.6 recall, there's a steeper drop in precision, indicating a point where the model starts making more false positive predictions to achieve higher recall. In my opinion, a good trade-off point is when recall is around 0.4 to 0.5 while precision is around 0.75. Therefore, I used a confidence score of 0.75 to plot output images of the validation set in Figure 4.

![finetuning-yolov3](https://github.com/user-attachments/assets/90bc60a2-d09f-4ebf-85c2-16bef8495c28)
Figure 2: Metrics of Yolov3 fine-tuning for 3 classes with MLFlow

![pr-curve-all](https://github.com/user-attachments/assets/53a8df10-dba9-4998-a997-f2a31ee5b335)
Figure 3: Precision-recall curve plot of each class with confidence 0.2


![example_images](https://github.com/user-attachments/assets/c2e27c46-3122-4715-b749-8bf8e2bbea06)
Figure 4: Example output images from the network with 0.75 as the confidence limit.

In my opinion, the main problem and benefit at the same time was pre-trained weights. I used them because it made the task much simpler. But at the same time, the pre-trained network had features of cars and trucks, bikes and motorbikes as well as other common objects both in Pascal and COCO. I tried to teach the network to forget those unwanted classes with just training 0.07% of all parameters. One thing that could be done is to create a dataset with no images of other objects rather than the 3 classes I chose. Another option would be to have a bigger dataset and bigger computing power with increasing trainable parameters. One example where the network could not fully forget trucks, and mix it with car class, can be seen in Figure 5.

![Figure_3](https://github.com/user-attachments/assets/b561aa78-d629-4b54-8ee8-615aa5c51686)

Figure 5: Example image where the network is confident a truck is a car. The confidence score was chosen as 0.75.

One other trial I did was to load all pre-trained weights, but not freeze them and train the whole network with a low learning rate so that I could both teach the 3 classes and also make it forget similar classes like trucks and motorbikes. But it overfitted quite fast. In Figure 6, it can be seen that while training loss decreases, validation loss increases, meaning overfitting to the training set. To eliminate this, one option was to add more data or choose a much smaller learning rate and early stop the training if it started to overfit. However, I did not spend more time on this because it required more computing power.

![full_network_overfitting](https://github.com/user-attachments/assets/008bf88d-cf8b-445f-a917-6e7aacf58bc6)
Figure 6: When training the whole network with pre-trained weights as a starting point, it started to overfit.

![finetuning-yolov3-trainval_loss](https://github.com/user-attachments/assets/aee14bd0-d317-41f4-a56f-7f2738bc2c7f)
Figure 7: Training and validation loss of the fine-tuning. It can be seen that both losses are aligned and there is no overfitting.

## Conclusion
Overall, I investigated COCO, Pascal VOC, and Yolo object detection annotation types, preprocessed a small version from the COCO image dataset with 3 classes, and augmented them to increase the versatility of the training set. I used pre-trained weights and froze gradients of layers with the same feature size just to concentrate on the last layers. This made me train only %0.07 of all trainable parameters. I did just a few trials to decide on the learning rate and loss function parameters and then completed a whole training while saving all important variables to MLflow. I got relatively good results and found out ideas that could improve the results.