### Project Overview

## Motivation

Computer vision has advanced rapidly because of improvements in artificial intelligence and deep learning models. However, applying these models to real world environments remains challenging, especially when objects do not maintain a consistent shape or orientation. Clothing is a useful example because garments are deformable objects: the same shirt may look completely different when it is folded, wrinkled, stretched out, or partially covered by another garment. 

## Project Practicality 

The practicality of this project comes from advancements in artificial intelligence (AI). AI have made many complex computer vision tasks more achievable and accessible. By researching and implementing these technologies, we can better understand their capabilities, identify their limitations, and explore ways to improve their performance in real-world applications. This research provides opportunities to develop more efficient, reliable, and intelligent systems that can contribute to future advancements in automation

## Technologies Used

- Python
- PyTorch
- SAM 3
- OpenCV
- Orbbec RGB-D Camera

### Methodology

## Approach
For this project, I chose Meta's Segment Anything Model 3 (SAM 3) as the foundation for instance segmentation. I selected this model because of my previous experience with the Segment Anything architecture and my access to an NVIDIA GPU capable of handling its computational demands. Using a general-purpose segmentation model allowed me to focus on developing a more specialized computer vision pipeline rather than training a model from scratch. Since the primary goal of this project is to explore what can be achieved through computer vision and artificial intelligence this approach provided greater flexibility to experiment with different techniques, evaluate their effectiveness, and identify potential applications in real-world scenarios.

## Implementation
![flow_chart](images/flow_chart.png)


### Data Collection
To collect training data, I randomly placed different pieces of clothing on the ground to introduce variations in shape, orientation, and position. This allowed me to test how well the model could detect clothing under different conditions. A key measure to success was to determine whether the model could successfully detect and segment a piece of clothing when it was hanging rather than lying on the ground to allow the clothing to better express its geometry.

### Image Processing
I captured RGB and depth data using an RGB-D camera. The depth data was aligned with the RGB image to ensure that corresponding pixels represented the same physical location. The RGB image was then prepared and sent to the segmentation model, while the depth data was retained for further processing.

### Model Implementation
I implemented Meta's SAM 3 using the Hugging Face Transformers library and PyTorch. The pretrained model was loaded onto an NVIDIA GPU using CUDA to improve processing speed. I provided the model with an RGB image and a text prompt specifying clothing as the target object. The model then generated segmentation masks, bounding boxes, and confidence scores for each detected piece of clothing.

### Post-Processing
The segmentation masks were resized to match the original image dimensions and applied to the aligned depth data. This allowed me to isolate each piece of clothing and retrieve its depth information without including the surrounding background. The masks were also overlaid onto the original RGB image to visually evaluate the segmentation results.

## Results


## Challenges and Limitations

## Comparisons and Findings

## Future Work

## Conclusion

## References