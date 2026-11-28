from src.tools import lookup_icd10

result = lookup_icd10.invoke({
    "diagnosis": "Essential hypertension"
})

print(result)