// BtDonchianBreakout, a strategy for NinjaTrader 8 from https://github.com/paolo993788/Algorithmic-trading (MIT license).
//
// Channel breakout with an ATR stop (Turtle system 1): buy stop one tick above the highest high of the last EntryPeriod
// bars, sell stop one tick below the lowest low; stop StopAtr ATRs from the fill, then the tighter of that stop and the
// ExitPeriod-bar channel; an opposite breakout reverses the position.
// The rules and defaults are those of backtest_engine.bars.plans.donchian_breakout; the platform's historical fills
// (Calculate.OnBarClose, Standard order fill resolution, entry orders alive for one bar, TimeInForce Gtc) follow the
// model of cpp/bars.hpp, so the trade list of the Strategy Analyzer can be reconciled with the Python backtest by
// backtest_engine.ninjatrader.reconciliation. Apply a commission template to the backtest account: commissions are
// not a strategy property. Prices are rounded to the tick grid half away from zero, as in Python.
#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Linq;
using System.Xml.Serialization;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    public class BtDonchianBreakout : Strategy
    {
        private ATR atr;
        private MAX entryHigh, exitHigh;
        private MIN entryLow, exitLow;
        private MarketPosition lastPosition = MarketPosition.Flat;
        private double entryStop = double.NaN;  // protective stop fixed at entry: fill -/+ StopAtr ATR (in ticks)
        private int stopTicks = 1;              // ATR stop distance decided at the close before the entry

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Donchian channel breakout with ATR stop and channel trailing exit (backtest_engine)";
                Name = "BtDonchianBreakout";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                ExitOnSessionCloseSeconds = 30;
                IsFillLimitOnTouch = false;
                MaximumBarsLookBack = MaximumBarsLookBack.TwoHundredFiftySix;
                OrderFillResolution = OrderFillResolution.Standard;
                Slippage = 0.0;
                StartBehavior = StartBehavior.WaitUntilFlat;
                TimeInForce = TimeInForce.Gtc;
                TraceOrders = false;
                RealtimeErrorHandling = RealtimeErrorHandling.StopCancelClose;
                StopTargetHandling = StopTargetHandling.PerEntryExecution;
                BarsRequiredToTrade = 20;
                IsInstantiatedOnEachOptimizationIteration = true;
                EntryPeriod = 20;
                ExitPeriod = 10;
                AtrPeriod = 20;
                StopAtr = 2.0;
                Contracts = 1;
                RiskPerTrade = 0.0;
            }
            else if (State == State.Configure)
            {
                BarsRequiredToTrade = Math.Max(EntryPeriod, AtrPeriod);
            }
            else if (State == State.DataLoaded)
            {
                atr = ATR(AtrPeriod);
                entryHigh = MAX(High, EntryPeriod);
                entryLow = MIN(Low, EntryPeriod);
                exitHigh = MAX(High, ExitPeriod);
                exitLow = MIN(Low, ExitPeriod);
            }
        }

        protected override void OnBarUpdate()
        {
            if (BarsInProgress != 0)
                return;
            if (Position.MarketPosition != lastPosition)
            {
                // A position opened (or reversed) during this bar: freeze its ATR stop from the previous decision.
                if (Position.MarketPosition == MarketPosition.Long)
                    entryStop = Position.AveragePrice - stopTicks * TickSize;
                else if (Position.MarketPosition == MarketPosition.Short)
                    entryStop = Position.AveragePrice + stopTicks * TickSize;
                lastPosition = Position.MarketPosition;
            }
            if (CurrentBar < Math.Max(EntryPeriod, AtrPeriod))
                return;

            double upper = RoundToTick(entryHigh[0]) + TickSize;                                   // buy stop
            double lower = RoundToTick(entryLow[0]) - TickSize;                                    // sell stop
            double longTrail = Math.Min(RoundToTick(exitLow[0]), RoundToTick(Close[0]) - TickSize);   // below the market
            double shortTrail = Math.Max(RoundToTick(exitHigh[0]), RoundToTick(Close[0]) + TickSize); // above the market
            stopTicks = Math.Max(1, (int)Math.Floor(Math.Abs(StopAtr * atr[0] / TickSize) + 0.5 + 1e-9));
            int contracts = Contracts;
            if (RiskPerTrade > 0)
                contracts = Math.Max(1, (int)Math.Floor(RiskPerTrade / (stopTicks * TickSize * Instrument.MasterInstrument.PointValue)));

            if (Position.MarketPosition == MarketPosition.Long)
            {
                SetStopLoss("Long", CalculationMode.Price, Math.Max(entryStop, longTrail), false);
            }
            else
            {
                SetStopLoss("Long", CalculationMode.Ticks, stopTicks, false);
                EnterLongStopMarket(0, false, contracts, upper, "Long");
            }
            if (Position.MarketPosition == MarketPosition.Short)
            {
                SetStopLoss("Short", CalculationMode.Price, Math.Min(entryStop, shortTrail), false);
            }
            else
            {
                SetStopLoss("Short", CalculationMode.Ticks, stopTicks, false);
                EnterShortStopMarket(0, false, contracts, lower, "Short");
            }
        }

        private double RoundToTick(double price)
        {
            return Math.Sign(price) * Math.Floor(Math.Abs(price) / TickSize + 0.5 + 1e-9) * TickSize;
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Entry period", Description = "Bars of the entry channel", Order = 1, GroupName = "Parameters")]
        public int EntryPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Exit period", Description = "Bars of the trailing exit channel", Order = 2, GroupName = "Parameters")]
        public int ExitPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "ATR period", Description = "Bars of the average true range", Order = 3, GroupName = "Parameters")]
        public int AtrPeriod { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, double.MaxValue)]
        [Display(Name = "Stop (ATRs)", Description = "Protective stop distance from the fill, in ATRs", Order = 4, GroupName = "Parameters")]
        public double StopAtr { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Contracts", Description = "Contracts per trade when RiskPerTrade is 0", Order = 5, GroupName = "Parameters")]
        public int Contracts { get; set; }

        [NinjaScriptProperty]
        [Range(0, double.MaxValue)]
        [Display(Name = "Risk per trade", Description = "Currency at risk at the stop (0: fixed contracts)", Order = 6, GroupName = "Parameters")]
        public double RiskPerTrade { get; set; }
        #endregion
    }
}
