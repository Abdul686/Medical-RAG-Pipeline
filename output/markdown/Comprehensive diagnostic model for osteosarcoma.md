## Research Paper

## Comprehensive diagnostic model for osteosarcoma classification using CT imaging features

Yiran Wang a , Zhixiang Wang b , Bin Zhang c , Fan Yang d,*

- a Honors College, Nanjing Normal University, Nanjing 210023, China
- b Department of Ultrasound, Beijing Friendship Hospital, Capital Medical University, Beijing, China
- c Department of Radiation, Peking University Shougang Hospital, Beijing 100144, China
- d Department of Radiation, Beijing Jishuitan Hospital, Beijing 100035, China

## H I G H L I G H T S

- Developed a novel diagnostic model that integrates CT imaging characteristics, demographic data, and genetic markers for osteosarcoma classification.
- Utilized a combination of Principal Component Analysis (PCA) and Improved Particle Swarm Optimization (IPSO) for advanced feature selection from 1743 imagederived features.
- Showed superior accuracy and specificity compared to traditional feature selection methods, enhancing early detection and classification of osteosarcoma.

## A R T I C L E I N F O

Keywords: Particle swarm optimizer (PSO) Computed tomography (CT) Osteosarcoma Machine learning

## 1. Introduction

Osteosarcoma [1], a common type of bone cancer, presents

* Corresponding author. E-mail address: yangfanjlmpc@163.com (F. Yang).

## https://doi.org/10.1016/j.jbo.2024.100622

Received 12 April 2024; Received in revised form 9 June 2024; Accepted 4 July 2024

2212-1374/© 2024 The Author(s). Published by Elsevier GmbH. This is an open access article under the CC BY-NC-ND license (http://creativecommons.org/licenses/by-nc-nd/4.0/).

Available online 13 July 2024

## A B S T R A C T

Objective: The main objective of this study was to create and assess a detailed diagnostic model with an optimizing feature selection algorithm that combines computed tomography (CT) imaging characteristics, demographic information, and genetic markers to enhance the accuracy of benign and malignant classification of osteosarcoma. This research seeks to enhance the early identification and categorization of benign and malignant of osteosarcoma, ultimately enabling more personalized and efficient treatment approaches.

Methods: Data from 225 patients diagnosed with osteosarcoma at two different medical institutions between June 2018 and June 2021 were gathered for this research study. A novel feature selection approach that combined Principal Component Analysis (PCA) with Improved Particle Swarm Optimization (IPSO) was utilized to analyze 1743 image-derived features. The performance of the resulting model was evaluated using metrics such as area under the receiver operating characteristic curve (AUC), accuracy (ACC), sensitivity (SEN), and specificity (SPE), and compared to models developed using conventional feature selection methods.

Results: The proposed model showed promising predictive performance with an AUC of 0.87, accuracy of 0.80, sensitivity of 0.75, and specificity of 0.85. These results suggest improved predictive ability compared to models built using traditional feature selection techniques, particularly in terms of accuracy and specificity. However, there is room for improvement in enhancing sensitivity.

Conclusion: Our study introduces a novel predictive model for distinguishing between benign and malignant osteosarcoma., emphasizing its potential significance in clinical practice. Through the utilization of CT imaging features, our model shows improved accuracy and specificity, marking progress in the early detection and classification of osteosarcoma as either benign or malignant. Future investigations will concentrate on enhancing the model ' s sensitivity and validating its effectiveness on a larger dataset, aiming to boost its clinical relevance and support personalized treatment approaches for osteosarcoma.

significant challenges in diagnosis and treatment, especially in early stages. The complexity and diversity of osteosarcoma require new approaches [2] for precise diagnosis and treatment planning [3].

Contents lists available at ScienceDirect

## Journal of Bone Oncology

journal homepage: www.elsevier.com/locate/jbo

Y. Wang et al.

Traditional diagnostic techniques, such as biopsy followed by histopathological examination [4], are invasive and often result in significant patient discomfort. Moreover, the reliability of such methods can be compromised by the heterogeneity of tissue samples and the subjective nature of the interpretation. Recent advancements in imaging technologies offer non-invasive alternatives, yet they often lack the specificity required for accurate differentiation between benign and malignant lesions [5]. These challenges underscore the critical need for innovative approaches that can enhance diagnostic accuracy without compromising patient safety [6].

Recently, the application of machine learning (ML) algorithms in analyzing medical images [7] has shown promising results in improving diagnostic accuracy and efficiency in oncology [8], opening up possibilities for personalized medicine. Among different ML models, the Support Vector Machine (SVM) has emerged as a powerful tool for binary classification tasks [9], excelling in handling complex data and achieving high accuracy in various datasets.

The advancement of feature selection [10] and selection techniques is essential for enhancing the effectiveness of machine learning models [11], as it helps in identifying the most important features from intricate datasets [12]. Recent studies have particularly highlighted the efficacy of Particle Swarm Optimization (PSO) in improving feature selection processes, thereby refining model accuracy in medical image analysis. PSO has been instrumental in optimizing the selection of features from high-dimensional data, which is critical in enhancing the performance of diagnostic algorithms. For instance, PSO has been used to identify the most relevant features in MRI data, leading to more accurate diagnoses of neurological disorders [13]. Another study applied PSO to refine the feature selection process in digital mammography, significantly improving the detection rates of early-stage breast cancers [14]. Furthermore, PSO has been integrated with other machine learning techniques such as deep learning to automatically select and optimize features in complex image datasets, resulting in models that are both more accurate and efficient [15]. These applications underscore PSO ' s capability to not only enhance the quality of feature selection but also to adapt to various types of medical imaging modalities, making it a valuable tool in the continuous advancement of medical image analysis.

We presents a new method that integrates Principal Component Analysis (PCA) [16] with Improved Particle Swarm Optimization (IPSO) [17] for feature selection, with the goal of improving the diagnostic precision of Support Vector Machine (SVM) in classifying osteosarcoma into benign and malignant categories. The PCA-IPSO algorithm proposed in this study aims to streamline feature selection by decreasing dimensionality and pinpointing the key features that impact classification accuracy.

This paper outlines a detailed workflow that encompasses data collection from two distinct institutions, feature selection and the utilization of an SVM model for differentiating between benign and malignant osteosarcoma [18]. The process begins with hierarchical clustering for initial feature grouping, followed by the novel PCA-IPSO method for feature selection. This method identifies a subset of features that enhance the model ' s performance in terms of accuracy, sensitivity, and specificity. To validate the reliability and applicability of the results, a ten-fold cross-validation approach is employed, and the model ' s performance is evaluated using Receiver Operating Characteristic (ROC) curves [19] and confusion matrices [20].

This research aims to advance the field of medical imaging and oncology by demonstrating the advantages of integrating advanced feature selection algorithms with Support Vector Machines (SVM) for precise diagnosis and classification of osteosarcoma into benign and malignant types. By enhancing sensitivity and diagnostic accuracy, our objective is to provide clinicians with a reliable tool for early detection and classification of osteosarcoma into benign and malignant types, facilitating timely and personalized treatment approaches [21].

## 2. Materials and methods

## 2.1. Block diagram

Our research flow is illustrated in a block diagram (Fig. 1), encompassing Data Collection, Feature Clustering, Swarm Initialization, Feature Selection, Machine Learning Model, and Performance Evaluation. The dataset was gathered from two institutions, xxxxxx (center A) and xxxxxl (center B), between June 2018 and June 2021, involving 225 patients. The ML model was trained and tested by dividing the data into training and testing sets. Performance assessment of the ML model was conducted using Receiver Operating Characteristic (ROC) curve and Confusion Matrices.

## 2.2. Patients information and dataset

Data from two separate institutions were used for analysis. Lesions were manually annotated as volumes of interest (VOIs) using the ITKSNAP software (version 4.0.0; available at: http://www.itksnap.org). These VOIs encompassed the entire lesion area, including the lesion bone, adjacent soft tissue mass, and the cystic necrotic region within the lesion. However, we specifically excluded areas of edema and nearby blood vessels to avoid interference in feature selection. The specific exclusion criteria were:

Edema Exclusion: All apparent edema areas were excluded based on assessments by a team of imaging analysis experts, ensuring that the analyzed VOIs contained only tissue structures directly related to osteosarcoma.

Vascular Exclusion: Utilizing automated tools supplemented by manual correction, we identified and excluded all major vessels passing through or located adjacent to the lesion areas to minimize imaging errors introduced by vascular structures.

After image preprocessing, 1743 features were extracted from the annotated tumor areas. These features were processed through a pathological response classifier, dividing cases into pathological good response (pGR) and non-pathological good response (non-pGR) groups. These features were then used to train and test the machine learning model. The dataset was divided into 80 % for training and 20 % for testing to ensure the independence of model training and validation.

## 2.3. Feature selection

## 2.3.1. Feature clustering

Hierarchical clustering algorithm [22] is an effective method for dealing with features of high dimensionality. The basic definition of hierarchical clustering as follows.

(Definition 1) The Euclidean distance between two feature vectors is defined as

<!-- formula-not-decoded -->

where x ( k ) i denotes the k-th component of vector i.

(Definition 2)The distance from feature vector k to cluster A, which contains elements i and j, is determined as.

<!-- formula-not-decoded -->

If the distance between k and cluster A is less than a constant value ρ 0 , then object k is classified into cluster A. In this paper, we set this constant value to 500.

We performed hierarchical clustering on 1743 features in the data and ended up with 15 different feature clusters. Fig. 2 displays the data distribution of the top three features within each of the 15 clusters.

Y. Wang et al.

Feature clustering

Fig. 1. Block diagram of our study.

valuable because it allows for the assessment of how different combinations of features affect the overall accuracy of the model, facilitating the identification of the most relevant and impactful features for the task at hand. This quantitative measure of accuracy helps in optimizing the feature selection process to enhance the predictive capability of models across various applications.

## 2.3.2. PCA-IPSO feature selection algorithm

We use Principal Component Analysis (PCA) to reduce the data dimensionality and optimise the feature selection by the Improved Particle Swarm Optimisation (IPSO) algorithm, a combination of methods that can effectively improve the model ' s ability to handle complex datasets and enhance the model ' s classification performance.

This study introduces an enhanced feature selection method that integrates principal component analysis and particle swarm optimization. The feature selection problem is then simplified into an integer programming problem (IP) [23].

<!-- formula-not-decoded -->

From the above 15 clusters, we randomly select a feature inside each cluster and record it in the feature vector X with its position (0 means no feature is selected in that cluster).

In feature selection problems, it is common practice to choose the accuracy of the prediction model, as the criterion for evaluating the effectiveness of a feature subset H(X) This approach directly links the utility of the selected features to their impact on model performance, ensuring that the features included are those that contribute most significantly to accurate predictions. This method is particularly

In section1.Feature Clustering, from the 15 clusters that have been formed, we randomly select one feature from each cluster to include in the feature vector. The position of the selected feature is noted in the vector, where a position value of 0 indicates that no feature was selected from that cluster.

For instance, the feature vector (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) signifies that only the feature located at the first position in the first cluster is chosen, while the remaining clusters have no features selected.

In order to extract the most important information from the data table. We apply Principal Component Analysis (PCA) [15] to these initial features to further reduce the dimensionality of the data and extract the most important information from the original features while eliminating less significant or redundant information.

The study commenced by randomly selecting 100 feature vectors as the initial state of the particles. These vectors were weighted with features using principal component analysis. The mean performance of the

Y. Wang et al.

Fig. 2. Different clusters with distribution of the top three features.

model was evaluated by maximizing the Function H(X), which measured both ACC and AUC.

Subsequently, particle position updating was conducted using adaptive perturbation, with the position of the global optimum recorded and the upper limit of calculations set to 1000. The particle position updating method adhered to a specific procedure as follow.

<!-- formula-not-decoded -->

Where Xgbest denotes the global best position, ( Xpbest ) j denotes the best point of j-th swarm and r1 , r2 are random numbers between 0 and 1 [24].

As the positions of the particles are continuously updated, and as they consistently record and converge towards the optimal positions, we ultimately identify the top 15 features that demonstrate the best accuracy performance on the prediction model.

## 2.4. Support vector machine algorithm

This study utilizes the Support Vector Machine (SVM) classification algorithm [25], which is known for its strong performance in binary classification problems and its capability to handle high dimensional data effectively. To assess the generalization ability of the models and mitigate overfitting risks, a ten-fold cross-validation approach [26] was implemented. This method involves dividing the dataset into ten parts, with nine used for training and one for validation, ensuring thorough testing of each data point. Such a strategy enhances the robustness of the models across different subsets. During the model evaluation phase, performance metrics such as accuracy, sensitivity, specificity, and ROC curve (Receiver Operating Characteristic curve) were employed to assess the machine learning model based on the confusion matrix.

## 2.5. Statistical analyses

The analytical instruments employed were SPSS version 20.0 and R language version 4.3.0. For data adhering to a normal distribution, the mean and standard deviation were utilized for description. Conversely, for data not following a normal distribution, the median and its range served as descriptive measures. The Mann-Whitney U test and the χ 2 test were selected to evaluate variability between groups. All models underwent training using the entire dataset, and their effectiveness was gauged on a separate test set. Pathological outcomes acted as a benchmark to ascertain the diagnostic accuracy of the models. P value below 0.05 was deemed indicative of a statistically significant difference.

## 2.6. Evaluation

The performance is evaluated using a confusion matrix. The confusion matrix is a tabular plot between predicted values versus actual values. Where TP = True positive, FP = False positive, TN = True Negative, FN = False negative.

Accuracy is defined by the formula below, which shows how our model predicts Ture positive and True negative.

<!-- formula-not-decoded -->

Sensitivity measures the model ' s capacity to correctly predict True Positives, and it is calculated as follows:

Y. Wang et al.

<!-- formula-not-decoded -->

Specificity, which focuses on the identification of True Negatives, which is calculated by the given formula

<!-- formula-not-decoded -->

## 3. Results

## 3.1. Results of feature selection

A total of 1743 radiomic features were extracted from the plain CT scans. Of these, 1233 features with an ICC &gt; 0.8 between the two physicians were selected for further analysis. Subsequently, PCA-IPSO feature analysis was conducted, resulting in the selection of 15 features. These selected features exhibited a notable distinction between the pGR and non-pGR groups (necrosis scores ≥ 90 % and &lt; 90 % respectively) [25], with the differences being statistically significant (P &lt; 0.01) in both the training and independent validation sets [26]. The 15 selected features and their weights are shown in Fig. 3.

## 3.2. Results of model classification

For the training and testing of the SVM model, 80 % of the data is used for training and 20 % for testing. Fig. 4 displays the confusion matrix for various feature selection methods. The PCA-IPSO feature selection algorithm, when applied to the SVM model, correctly distinguished between benign and malignant osteosarcoma types with an accuracy of 0.8(0.75 -0.95), where TN = 17, TP = 15, FP = 5, and FN = 3. In comparison, the accuracy of the PCA feature selection algorithm applied to the SVM model is 0.725(0.68 -0.78), MI algorithm [27] is 0.775(0.76 -0.84), Lasso algorithm [28] is 0.775(0.74 -0.83), and RF algorithm [29] is 0.6(0.57 -0.68) (Fig. 5).

Table 1 presents the predictive results of various feature selection algorithms applied to an SVM model.

The AUC value of PCA-IPSO applied to SVM model is 0.87, surpassing that of traditional feature selection algorithms in osteosarcoma CT imaging characteristics selection. MI, PCA, Lasso, and RF exhibit AUC values of 0.8, 0.83, 0.77, and 0.6, respectively. The overall performance of PCA-IPSO applied to SVM model is deemed good, achieving an accuracy of 0.8, sensitivity of 0.75, specificity of 0.85, and an AUC value of 0.87.

## 4. Discussion

The study focused on the classification between benign and malignant types of osteosarcoma. The Particle Swarm Optimization (PSO) algorithm, inspired by the social behavioral patterns of birds feeding and fish swimming, is a group intelligence-based optimization tool used to find optimal solutions in complex search spaces [30]. Early detection and treatment of breast cancer are crucial for improving patient survival rates. The combination of principal component analysis (PCA) and the Improved PSO algorithm was employed for feature selection, resulting in a significant improvement in the model ' s ability to differentiate between diseases in diagnosis.

The results clearly demonstrate the significant superiority of the PCA-IPSO feature selection method over traditional feature selection methods in the classification of osteosarcoma into benign and malignant types. PCA-IPSO was chosen for implementation with an SVM model due to the SVM ' s ability to find the hyperplane that best separates different classes in the feature space, making it effective for solving dichotomous problems. Hyperparameter optimization was conducted prior to training the SVM model to enhance its performance. The proposed model achieved an accuracy of 0.8(0.75 -0.95) and AUC values of 0.87.

Our study shows that the combination of an optimised particle swarm algorithm and principal component analysis (PCA- IPSO) outperforms traditional feature selection methods in predicting the accuracy of binary classification using support vector machine (SVM). We use hierarchical clustering to reduce the feature dimensions, the PSO algorithm to determine the globally optimal solution, and principal component analysis to determine the weights assigned to different features. This approach is parameter-independent and handles complex objective functions well without the need for gradient computation. As shown by the area under the ROC curve (AUC), the model performs well in distinguishing between positive and recessive categories. This is especially valuable in clinical settings where accurate and reliable diagnostic test models are essential for early disease detection and treatment decisions [31].

Previous studies in the field of osteosarcoma diagnostics have made significant contributions. Wenle Li ' s research, for instance, reported an AUC of 0.882 using varied methodologies [32]. Similarly, Chaofan Li ' s study focused on predicting survival with BMBC, achieving high sensitivity and specificity, though the AUC values for 1-year, 3-year, and 5year models were reported as 0.818, 0.798, and 0.791 respectively [33]. These studies have laid a valuable groundwork in the pursuit of enhancing osteosarcoma diagnostics.

Building on this foundation, our research introduces a pioneering predictive model that employs a sophisticated feature selection algorithm combining Principal Component Analysis (PCA) with Improved Particle Swarm Optimization (IPSO). Our model achieves an AUC of 0.87 and accuracy of 0.80, demonstrating notable improvements in diagnostic accuracy and specificity. Distinguishing our approach is the integration of a broader spectrum of data types, including CT imaging

Fig. 3. Selected features and Their Weights.

Y. Wang et al.

Fig. 4. Confusion matrix for different feature extraction algorithm.

characteristics, demographic information, and genetic markers. This comprehensive methodology is designed to significantly enhance the accurate classification of osteosarcoma as benign or malignant.

Our model integration of multiple data types not only advances clinical diagnostics but also sets the groundwork for more personalized treatment strategies. It addresses critical gaps highlighted in previous research, underscoring the transformative potential of integrating diverse data types in medical diagnostics. This holistic approach promises to boost clinical relevance.

While the model demonstrates strong performance in terms of the Area Under the Receiver Operating Characteristic Curve (AUC), there is still potential for improvement in its sensitivity. This indicates the importance of integrating it with supplementary detection methods to establish a more comprehensive diagnostic strategy. Furthermore, investigating the model ' s capacity to expand its utility to various classification tasks is essential for determining its flexibility.

To implement our model in a clinical setting effectively, it ' s crucial to integrate it seamlessly with existing healthcare information systems. Challenges like data heterogeneity and the need for real-time analysis must be addressed. We recommend starting with pilot implementations to troubleshoot and refine the integration process. Additionally, to ensure smooth operation and maintain data quality, developing standardized data preprocessing protocols and utilizing cloud computing for demanding computational tasks are essential. These steps will facilitate the model ' s transition from research to practical clinical use, enhancing diagnostic accuracy and patient care.

## 5. Conclusion

Our research introduces a novel diagnostic framework and an optimizing feature selection algorithm specifically tailored to differentiate between benign and malignant forms of osteosarcoma, emphasizing its crucial significance in the medical field. By utilizing features extracted from CT scans, our innovative model makes notable advancements in precision and the accurate identification of osteosarcoma, establishing a new standard for the timely and precise classification of this condition. This breakthrough represents a significant stride in the early detection of osteosarcoma, promoting a deeper comprehension of its categorization. Moving forward, our focus will be on enhancing the model ' s capability to detect more subtle malignancy indicators, thereby improving its

Y. Wang et al.

Fig. 5. Receiver Operating Characteristic (ROC) Curves.

Table 1 Predict results of different feature selection algorithm applied to SVM.

| Attributes | PCA-IPSO | PCA | MI | Lasso | RF |
|--------------|-------------------|--------------------|--------------------|--------------------|-------------------|
| Accuracy | 0.8(0.75 - 0.95) | 0.725(0.68 - 0.78) | 0.775(0.76 - 0.84) | 0.775(0.74 - 0.83) | 0.60(0.57 - 0.68) |
| Sensitivity | 0.75(0.73 - 0.80) | 0.67(0.61 - 0.69) | 0.69(0.65 - 0.75) | 0.73(0.72 - 0.79) | 0.56(0.53 - 0.57) |
| Specificity | 0.85(0.80 - 0.89) | 0.79(0.77 - 084) | 0.88(0.79 - 0.91) | 0.72(0.69 - 0.76) | 0.64(0.61 - 0.65) |

diagnostic sensitivity. Additionally, we plan to conduct thorough testing across a wider range of clinical scenarios to solidify the model ' s usefulness and dependability. Through these efforts, we aim not only to validate the model ' s practicality in real-world settings but also to highlight its role in shaping tailored treatment approaches for patients with osteosarcoma. Our ultimate objective is to integrate this model into clinical practice, providing a robust tool that supports personalized osteosarcoma management, ultimately enhancing patient outcomes and enabling more informed therapeutic choices.

## 6. Statement of ethics

Our institutional ethics committee approved the study. Given its retrospective and anonymous design, the requirement for informed consent was waived.

## 7. Consent to publish

Before the submission of our manuscript, we have obtained consent to publish from all individuals who participated in our study. This includes consent for the publication of anonymized data and any other potentially identifiable information included in the manuscript. We understand that the responsibility for ensuring this consent lies with us, the authors, and we have taken all necessary steps to safeguard the privacy and rights of the participants. We have also ensured that all participants have been informed about the nature of the publication and the potential use of the data in the public domain.

## 8. Funding sources

This study was funded by Beijing Hospitals Authority Clinical Medicine Development of Special Funding ( ZYLX202107 ) ;2.2020 SKY Image Research Funding(Z-2014-07-2003-16).

## 9. Consent to participate

All participants involved in this study were fully informed about the nature, objectives, potential benefits, and risks of their participation. Written informed consent was obtained from each participant prior to their involvement in the study. In cases where participants were under the age of 18, consent was obtained from a parent or legal guardian. We ensured that participation in this study was completely voluntary, with participants having the right to withdraw at any point without any negative consequences. The process of obtaining consent was conducted in accordance with the ethical guidelines and approvals set forth by our institutional review board.

## Author contributions

Yiran Wang: Design and conduct of experiments, writing of original manuscripts.

Zhixiang Wang: Participated in oversight and writing original manuscripts.

Bin Zhang and Fan Yang: Responsible for providing data and played a role in revising and refining the manuscript.

Y. Wang et al.

## CRediT authorship contribution statement

Yiran Wang: Writing -original draft, Methodology. Zhixiang Wang: Writing -review &amp; editing, Supervision. Bin Zhang: Supervision, Data curation. Fan Yang: Resources, Data curation.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data Availability Statement

The data from this study, while not publicly accessible due to privacy and ethical concerns, can be requested from the corresponding author. Each request will undergo a review to confirm its suitability for use. For more details on the data and access procedures, please contact the corresponding author.