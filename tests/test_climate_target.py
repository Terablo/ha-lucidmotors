"""Tests for choosing a target temperature while climate is off."""

from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from homeassistant.components.climate import ClimateEntityFeature, HVACMode
from lucidmotors import HvacPower, Vehicle

from custom_components.lucidmotors.climate import CLIMATE_DESCRIPTION, LucidClimate


class TestTargetWhileOff(IsolatedAsyncioTestCase):
    """Exercise the climate entity with a simulated vehicle."""

    def setUp(self) -> None:
        """Start with climate off and a last target of 20."""
        self.vehicle = Vehicle()
        self.hvac = self.vehicle.state.hvac
        self.hvac.power = HvacPower.HVAC_OFF
        self.hvac.front_left_set_temperature = 20
        coordinator = Mock()
        coordinator.get_vehicle.return_value = self.vehicle
        coordinator.expect_update = AsyncMock()
        self.set_temperature = AsyncMock()
        coordinator.api.set_cabin_temperature = self.set_temperature
        self.entity = LucidClimate(coordinator, self.vehicle, CLIMATE_DESCRIPTION)
        self.entity.async_write_ha_state = Mock()
        self.entity._handle_coordinator_update()

    def test_target_is_supported_while_off(self) -> None:
        """Home Assistant refuses set_temperature without the feature."""
        self.assertEqual(self.entity.hvac_mode, HVACMode.OFF)
        self.assertTrue(
            self.entity.supported_features & ClimateEntityFeature.TARGET_TEMPERATURE
        )

    async def test_target_alone_waits_for_the_next_start(self) -> None:
        """A target must not start climate, and must survive an update."""
        await self.entity.async_set_temperature(temperature=23)
        self.set_temperature.assert_not_awaited()
        self.entity._handle_coordinator_update()
        self.assertEqual(self.entity.target_temperature, 23)

        await self.entity.async_set_hvac_mode(HVACMode.HEAT_COOL)
        self.set_temperature.assert_awaited_once_with(self.vehicle, 23)

    async def test_target_with_mode_starts_in_one_request(self) -> None:
        """One request carries both the start and the target."""
        await self.entity.async_set_temperature(
            temperature=23, hvac_mode=HVACMode.HEAT_COOL
        )
        self.set_temperature.assert_awaited_once_with(self.vehicle, 23)
        self.entity._handle_coordinator_update()
        self.assertEqual(self.entity.target_temperature, 23)

    async def test_target_with_off_stops(self) -> None:
        """A mode of off stops climate whatever the temperature."""
        self.hvac.power = HvacPower.HVAC_ON
        self.entity._handle_coordinator_update()
        await self.entity.async_set_temperature(temperature=23, hvac_mode=HVACMode.OFF)
        self.set_temperature.assert_awaited_once_with(self.vehicle, None)

    async def test_car_takes_over_once_running(self) -> None:
        """The chosen target is dropped when the car reports its own."""
        await self.entity.async_set_temperature(temperature=23)
        self.hvac.power = HvacPower.HVAC_PRECONDITION
        self.hvac.front_left_set_temperature = 21
        self.entity._handle_coordinator_update()
        self.assertEqual(self.entity.target_temperature, 21)
        self.hvac.power = HvacPower.HVAC_OFF
        self.entity._handle_coordinator_update()
        self.assertEqual(self.entity.target_temperature, 21)

    async def test_target_while_running_is_sent(self) -> None:
        """Changing the target of running climate is unchanged."""
        self.hvac.power = HvacPower.HVAC_ON
        self.entity._handle_coordinator_update()
        await self.entity.async_set_temperature(temperature=23)
        self.set_temperature.assert_awaited_once_with(self.vehicle, 23)
