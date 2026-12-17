import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR / "src"))

from kivy.app import App
from kivy.clock import Clock
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView


class MoneyaiApp(App):
    def build(self):
        self.title = "Moneyai"

        root = BoxLayout(orientation="vertical", padding=16, spacing=12)
        root.add_widget(Label(
            text="Moneyai - ICT research demo",
            size_hint_y=None,
            height="48dp",
        ))
        root.add_widget(Label(
            text="Runs the synthetic backtest only. It never places live orders.",
            size_hint_y=None,
            height="64dp",
        ))

        run_button = Button(
            text="Run 40-day synthetic backtest",
            size_hint_y=None,
            height="48dp",
        )
        run_button.bind(on_release=self.run_demo)
        root.add_widget(run_button)

        self.output = Label(
            text="Ready",
            size_hint_y=None,
            text_size=(None, None),
            halign="left",
            valign="top",
        )
        self.output.bind(texture_size=self._update_output_height)

        scroll = ScrollView()
        scroll.add_widget(self.output)
        root.add_widget(scroll)
        return root

    def _update_output_height(self, _instance, texture_size):
        self.output.height = texture_size[1]
        self.output.text_size = (self.output.width, None)

    def run_demo(self, _button):
        self.output.text = "Running synthetic backtest..."
        Clock.schedule_once(self._run_demo, 0)

    def _run_demo(self, _dt):
        try:
            os.chdir(APP_DIR)
            from ict_bot import backtest, market_data
            from ict_bot.config import load_config

            cfg = load_config("config/backtest.yaml")
            df = market_data.generate_synthetic_candles(days=40)
            frames, quality = backtest.prepare_frames(cfg, df)
            result = backtest.run_backtest(cfg, df, prepared=(frames, quality))

            metrics = result.stats
            trades = len(result.trades)
            net_pnl = result.stats.get("net_pnl")
            if net_pnl is None:
                net_pnl = float(result.trades["pnl_net"].sum()) if trades else 0.0

            self.output.text = (
                "Synthetic backtest complete\n"
                f"Trades: {trades}\n"
                f"Net PnL: {net_pnl:.2f}\n"
                "This result is not investment advice."
            )
        except Exception as exc:
            self.output.text = f"Backtest failed: {type(exc).__name__}: {exc}"


if __name__ == "__main__":
    MoneyaiApp().run()
