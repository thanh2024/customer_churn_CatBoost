import unittest
from datetime import date

from churn_mlops.data.validation import DataQualityError, validate_csv


class QualityTest(unittest.TestCase):
    month = date(2026, 3, 1)

    def test_labels_require_valid_date_month_and_binary_churn(self):
        good = b"customer_id,snapshot_date,Churn,label_source\na,2026-03-01,1,actual\n"
        self.assertEqual(validate_csv(good, "labels", self.month).iloc[0]["Churn"], 1)
        for bad in (b"2026-02-01", b"2026-03-41"):
            with self.subTest(date=bad), self.assertRaises(DataQualityError):
                validate_csv(good.replace(b"2026-03-01", bad), "labels", self.month)
        with self.assertRaises(DataQualityError):
            validate_csv(good.replace(b",1,", b",2,"), "labels", self.month)

    def test_rejects_duplicate_records_headers_empty_and_malformed_csv(self):
        header = b"customer_id,snapshot_date,Churn\n"
        for payload in (
            header, header + b"a,2026-03-01,1\na,2026-03-01,0\n",
            header + b"a,2026-03-01,1,extra\n",
            b"customer_id,snapshot_date,Churn,Churn\na,2026-03-01,1,0\n",
            b"\xff",
        ):
            with self.subTest(payload=payload), self.assertRaises(DataQualityError):
                validate_csv(payload, "labels", self.month)

    def test_features_enforce_supplied_contract_and_required_values(self):
        fields = {f"feature_{i}": "number" for i in range(11)}
        header = (",".join(fields) + "\n").encode()
        row = b",".join([b"2.5"] * 11) + b"\n"
        frame = validate_csv(header + row * 2, "features", self.month, fields)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[0]["feature_0"], 2.5)
        with self.assertRaises(DataQualityError):
            validate_csv(header + row.replace(b"2.5", b"nan", 1), "features", self.month, fields)
        with self.assertRaises(DataQualityError):
            validate_csv(header.replace(b"feature_0", b"another"), "features", self.month, fields)

    def test_features_project_source_columns_and_validate_missing_charges(self):
        fields = {"tenure": "integer", "TotalCharges": "number"}
        header = b"customerID,tenure,TotalCharges,gender\n"
        frame = validate_csv(header + b"a,0, ,Male\n", "features", self.month, fields)
        self.assertEqual(list(frame.columns), list(fields))
        self.assertTrue(frame["TotalCharges"].isna().all())
        with self.assertRaises(DataQualityError):
            validate_csv(header + b"a,1,,Male\n", "features", self.month, fields)

    def test_features_keep_and_normalize_inline_churn_labels(self):
        fields = {"tenure": "integer", "TotalCharges": "number"}
        header = b"tenure,TotalCharges,Churn\n"
        payload = header + b"1,20,Yes\n2,30,No\n3,40,1\n4,50,0\n"
        frame = validate_csv(payload, "features", self.month, fields)
        self.assertEqual(frame["Churn"].tolist(), [1, 0, 1, 0])
        with self.assertRaises(DataQualityError):
            validate_csv(header + b"1,20,\n", "features", self.month, fields)
