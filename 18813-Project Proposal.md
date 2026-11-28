Reducing Membership Inference Risk in Clinical Prediction

Technical Project

Sri Datta Bandreddi   	Rohan Narasimha  
					

## 

## 

## 

## 

## 

## 

## **Problem Setting**

Hospitals train models on patient records to predict readmission, deterioration, and future care needs. These models can be useful, but they can also retain information about the patients used to train them. An attacker who can query a model may be able to determine whether a specific patient was in its training data. This is called membership inference (Shokri et al., 2017). In health care, membership itself can be sensitive. For example, appearing in a model trained on an HIV cohort may reveal that a patient has HIV.  
This risk is not equal across patients. Training usually minimizes average loss, so models fit common patient profiles well and serve small groups worse (Hashimoto et al., 2018). Rare records, such as unusual conditions or lab values, tend to be memorized and are easier to identify (Long et al., 2018), and we expect patients from small demographic groups to be exposed for the same reason. We study tabular clinical prediction in a setting where an attacker can query the model but cannot access its parameters.

## **Motivation**

Current safeguards fall short in two ways:

1\. De-identification protects the data, not the model. HIPAA permits use of data once specified identifiers are removed (45 C.F.R. § 164.514(a)–(b); Cen, 2026c), but a model trained on that data can still reveal who was in it.  
2\. Differential privacy protects the model but costs accuracy. DP-SGD (Abadi et al., 2016\) limits each record's influence and adds noise during training, and the accuracy loss falls hardest on underrepresented groups (Bagdasaryan et al., 2019), including in clinical prediction (Suriyakumar et al., 2021).

The patients most exposed to membership inference may be the same patients whose predictions suffer most under broad defenses. A privacy defense should therefore be judged on two outcomes: how much leakage it stops, and who pays for it in accuracy.

**Proposal Summary**

We propose to find the features that drive membership leakage and protect only those. We train a membership-inference attacker, use SHAP (Lundberg and Lee, 2017\) to rank the features it relies on, and perturb the top-ranked features with calibrated noise and vector quantization before retraining. We evaluate against a newly trained attacker and compare with random-feature perturbation, regularization, and DP-SGD at similar accuracy, measuring attack success and accuracy separately for majority and minority patients.

## **Project Plan**

Our plan for the project is to develop and evaluate an improved method of providing differential privacy guarantees to the dataset in health record data that balances privacy along with the accuracy a model trained on the data can achieve.   
We plan to use an open source dataset of health records in order to evaluate our hypothesized approach. An open source dataset probably has PII scraped, so we plan to use an AI tool to autogenerate labels that could simulate a dataset where there is information that could be aggregated and linked to a person.  
In order to evaluate the level of differential privacy within the data we plan to use the tensorflow-privacy module to compute the value of ϵ in the differential privacy equation. We define membership here as belonging to the subset of individuals with the specific feature combination. Our adversary here would be a small neural network that is trained to predict the individual's id given the remaining features, and we would obtain its predictions for each data point as the softmax score of the point being classified as each individual in the dataset. The tensorflow-privacy module takes the softmax scores of the true labels along with the random labels and then outputs the minimum value of ϵ that satisfies the differential privacy equation.   
We also must ensure that the dataset is still usable after feature removal. To predict the true label from the data(this label is the actual objective of the dataset and not the individual's id. For example the true label may be disease diagnosis) we plan to train another neural network, which once trained provides the highest level of accuracy we can achieve from training on the data. We want to balance this along with our ϵ value.  
To obtain a baseline to measure against we plan to remove the features that are highly correlated with the true label. Although PII may already be removed any other features existing in the dataset that a model can reasonably guess that has a high probability of being associated with a particular individual must be removed. After this we would obtain the value of ϵ which our baseline level of differential privacy along with the corresponding achievable accuracy.  
In order to improve upon the baseline for a more informed identification of feature combinations identifying the individual, we plan to use Shap to find the features that best explain why the classification was made to assign the highest probability to the true class. Once we identify the features this way we plan to apply a combination of Gaussian Noise addition along with vector quantization to prevent a row from having unique embeddings that could possibly be reverse engineered to discover the individual. We keep iterating through this process until we achieve the optimal value of ϵ.

**Project Milestone Plan:**

| Timeline | Dates | Task / Description |
| :---- | :---- | :---- |
| First week | Nov 11 \- 13 | Collect the data and make dataset |
| 2nd week | Nov 16 \- 17 | Evaluate baseline method on the data |
| 2nd week | Nov 18 \- 20 | Implement project plan to iteratively add noise to the features to find the best combination of features to retain and add noise to that achieves the lowest value of ϵ |
| 3rd week | Nov 23 \- 24 | Collect evaluation of results such as how much we are able to reduce ϵ while also maintaining performance of the dataset. Train another model on the same data to be able to predict the true label and balance accuracy with ϵ.  |
| 3rd week | Nov 25 \- 27 | Compile the results into a report |

**Roles and Responsibilities:**

| Team Member | Responsibilities |
| :---- | :---- |
| Rohan | Implementation of project plan algorithm and baseline method testing. |
| Datta | Data collection, training model on prediction accuracy on the data |
| Rohan and Datta | Compiling table of ϵ vs accuracy and final report. |

## References

Abadi, M., et al. (2016). Deep learning with differential privacy. ACM CCS, 308–318.  
Bagdasaryan, E., Poursaeed, O., and Shmatikov, V. (2019). Differential privacy has disparate impact on model accuracy. NeurIPS 32\.  
Cen, S. (2026a). Lecture 2: Fairness I (Foundations). 18-813/19-746, Carnegie Mellon University.  
Cen, S. (2026b). Lecture 6: Privacy II (Methods). 18-813/19-746, Carnegie Mellon University.  
Cen, S. (2026c). Lecture 7: Privacy III (Governance). 18-813/19-746, Carnegie Mellon University.  
Long, Y., et al. (2018). Understanding membership inferences on well-generalized learning models. arXiv:1802.04889.  
Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 30\.  
Shokri, R., Stronati, M., Song, C., and Shmatikov, V. (2017). Membership inference attacks against machine learning models. IEEE S\&P, 3–18.  
Suriyakumar, V. M., Papernot, N., Goldenberg, A., and Ghassemi, M. (2021). Chasing your long tails: Differentially private prediction in health care settings. ACM FAccT, 723–734.  
U.S. Dept. of Health and Human Services. 45 C.F.R. § 164.514(a)–(b), De-identification of protected health information.