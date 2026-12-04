            f"{roc_auc:.4f}"
        )


    st.divider()


    st.subheader(
        "Global Test Confusion Matrix"
    )


    confusion = pd.DataFrame(
        {
            "Predicted Low Risk": [648, 8],
            "Predicted CKD Risk": [311, 62]
        },
        index=[
            "Actual Low Risk",
            "Actual CKD Risk"
        ]
    )


    st.dataframe(
        confusion,
        use_container_width=True
    )


    st.subheader(
        "Interpretation"
    )

    st.write(
        """
The current federated model demonstrates high sensitivity
for the CKD-risk class, with a global test recall of
approximately 88.57% at the 0.50 threshold.

Because the dataset is highly imbalanced, precision,
recall, F1-score and ROC-AUC should be considered alongside
accuracy.
"""
    )


    st.subheader(
        "Threshold Analysis"
    )

    threshold_data = pd.DataFrame(
        {
            "Threshold": [
                0.50,
                0.55,
                0.60,
                0.65,
                0.70
            ],

            "Accuracy": [
                0.6093,
                0.7568,
                0.8435,
                0.8795,
                0.9125
            ],

            "Precision": [
                0.1438,
                0.2122,
                0.2714,
                0.3099,
                0.3571
            ],

            "Recall": [
                0.9571,
                0.9000,
                0.7714,
                0.6286,
                0.3571
            ],

            "F1": [
                0.2500,
                0.3433,
                0.4015,
                0.4151,
                0.3571
            ]
        }
    )

    st.dataframe(
        threshold_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The selected deployment threshold is 0.65, "
        "which provided the highest F1-score in the "
        "threshold analysis performed in the Colab notebook."
    )
