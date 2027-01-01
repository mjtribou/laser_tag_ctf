package ctf.lasertag.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The same rules as in tests/test_mini_map.py. */
class MiniMapTest {
    private val floor = (0 until 10).flatMap { x -> (0 until 10).map { y -> Blocks.Cell(x, y, -1) to 0 } }.toMap()
    private val plan = FloorPlan.of(Blocks(floor, 1.0), listOf(Vec(5.0, 5.0, 0.0)))

    private fun snapshot(carrier: String = "null", seen: String = "[]") = Snapshot.parse(Json.parseObject("""{"time": 1,
        "players": [{"pid": 1, "team": 0, "x": 2, "y": 2, "yaw": 90}, {"pid": 2, "team": 0, "x": 3, "y": 2}, {"pid": 3, "team": 1, "x": 9, "y": 2},
                    {"pid": 4, "team": 1, "x": 9, "y": 9}, {"pid": 5, "team": 1, "x": 9, "y": 5, "alive": false}],
        "flags": [{"team": 2, "carried_by": $carrier, "x": 9, "y": 2}], "seen": $seen}"""))

    private fun marks(s: Snapshot, team: Int?) = MiniMap.marks(s, emptyList(), team, 1, MapView(2.5, 2.0, 30.0), true)

    @Test fun showsYourTeamAndWhomItSees() {
        val none = marks(snapshot(), RED).filter { it.team != null }
        assertEquals(listOf(RED, RED), none.map { it.team })
        assertEquals(30.0, none.single { it.you }.yaw!!, 1e-9); assertEquals(2.5, none.single { it.you }.x, 1e-9)
        val one = marks(snapshot(seen = "[[3, 8.0, 2.0, 1.5], [5, 9.0, 5.0, 0.1]]"), RED).single { it.team == BLUE }
        assertEquals(8.0, one.x, 1e-9); assertEquals(2.0, one.y, 1e-9); assertEquals(0.5f, one.strength, 1e-5f)
        assertEquals(null, one.yaw)
        assertTrue(marks(snapshot(seen = "[[3, 8.0, 2.0, 3.5]]"), RED).none { it.team == BLUE })
        assertEquals(4, marks(snapshot(), null).count { it.team != null })
    }

    @Test fun peopleOnYourSideStandOut() {
        fun friends(team: Int?) = marks(Snapshot.parse(Json.parseObject("""{"time": 1, "players": [{"pid": 1, "team": 0, "human": true}, {"pid": 2, "team": 0, "x": 3, "human": true},
            {"pid": 3, "team": 0, "x": 4}, {"pid": 4, "team": 1, "x": 9, "human": true}], "flags": [], "seen": [[4, 9.0, 0.0, 0.1]]}""")), team).filter { it.friend }.map { it.x }
        assertEquals(listOf(3.0), friends(RED))
        assertTrue(friends(null).isEmpty())  // who only watches needs the colours of the teams
    }

    @Test fun theFlagDoesNotGiveItsCarrierAway() {
        fun flag(s: Snapshot, team: Int?) = marks(s, team).any { it.team == null }
        assertTrue(flag(snapshot(), RED) && flag(snapshot("1"), RED) && flag(snapshot("3"), null) && flag(snapshot("3"), BLUE))
        assertFalse(flag(snapshot("3"), RED))
        assertFalse(flag(snapshot("3", "[[3, 8.0, 2.0, 1.5]]"), RED))
        assertTrue(flag(snapshot("3", "[[3, 9.0, 2.0, 0.1]]"), RED))
    }

    private fun near(x: Double, y: Double, onMap: Boolean, s: MapSpot) {
        assertEquals(x, s.x.toDouble(), 1e-3); assertEquals(y, s.y.toDouble(), 1e-3); assertEquals(onMap, s.onMap)
    }

    @Test fun theWholeArenaLiesStill() {
        val frame = MapFrame.Whole(plan, 3f)
        near(0.0, 30.0, true, frame.place(0.0, 0.0)); near(24.0, 6.0, true, frame.place(8.0, 8.0))
        assertEquals(90f, frame.turn(90.0))
    }

    @Test fun theRoundMapTurnsWithYou() {
        // At 90 degrees you look towards smaller x, and north is to the right.
        val frame = MapFrame.Around(MapView(5.0, 5.0, 90.0), 10.0, 100f)
        near(100.0, 100.0, true, frame.place(5.0, 5.0)); near(100.0, 50.0, true, frame.place(0.0, 5.0))
        near(150.0, 100.0, true, frame.place(5.0, 10.0)); near(100.0, 200.0, false, frame.place(45.0, 5.0))
        assertEquals(0f, frame.turn(90.0))
    }
}
