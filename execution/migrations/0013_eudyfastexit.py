from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [("execution", "0012_operationreport_accounting_status")]
    operations = [migrations.CreateModel(name="EudyFastExit", fields=[
        ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
        ("entry_price", models.DecimalField(max_digits=28, decimal_places=10)),
        ("contract_size", models.DecimalField(max_digits=28, decimal_places=10)),
        ("started_at", models.DateTimeField()),
        ("finished_at", models.DateTimeField(db_index=True, null=True)),
        ("reason", models.CharField(max_length=32, blank=True, default="")),
        ("entry", models.OneToOneField(on_delete=django.db.models.deletion.PROTECT, to="execution.order")),
    ])]
